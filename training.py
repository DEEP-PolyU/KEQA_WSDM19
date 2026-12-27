"""Train the KEQA detector or one of the two embedding regressors."""

from argparse import ArgumentParser, Namespace
from itertools import chain, count
from math import ceil
from pathlib import Path

import torch
from torch import nn

from evaluation import evaluation, get_names_for_entities
from keqa import (batches, build_model, common_options, detect, encode, graph_table,
                  positive, questions, save_checkpoint, setup, vocabulary, word_vectors)
from trim_names import read_rows


def arguments(task, argv):
    parser = ArgumentParser(description=f"Train KEQA ({task})")
    common_options(parser, 16 if task == "dete" else 32)
    if task == "dete":
        parser.add_argument("--entity_detection_mode", required=True, type=str.upper, choices=("GRU", "LSTM"))
        parser.add_argument("--dete_prefix", default="dete")
        parser.add_argument("--words_dim", type=positive, help="check vector width (default: infer from cache)")
    else:
        parser.add_argument("--qa_mode", required=True, type=str.upper, choices=("GRU", "LSTM"))
        parser.add_argument("--embed_dim", type=positive, default=250)
        parser.add_argument("--best_prefix", default=task)
        parser.add_argument("--output_channel", type=positive, default=300, help="legacy option, unused by RNNs")
    parser.add_argument("--epochs", type=positive, help="maximum epochs (default: early stopping only)")
    parser.add_argument("--lr", type=float, default=0.0002 if task == "entity" else 0.0003)
    parser.add_argument("--dev_every", type=positive, default=12000 if task == "dete" else 10000)
    parser.add_argument("--log_every", type=positive, default=2000)
    parser.add_argument("--patience", type=int, default={"dete": 15, "entity": 10, "pred": 12}[task])
    parser.add_argument("--num_layer", type=positive, default=2)
    parser.add_argument("--rnn_fc_dropout", type=float, default=0.3)
    parser.add_argument("--hidden_size", type=positive, default=300)
    parser.add_argument("--rnn_dropout", type=float, default=0.3)
    parser.add_argument("--clip_gradient", type=float, default=0.6)
    parser.add_argument("--vector_cache", type=Path, default=Path("data/sq_glove300d.pt"))
    parser.add_argument("--weight_decay", type=float, default=0)
    parser.add_argument("--fix_embed", action="store_false", dest="train_embed")
    args = parser.parse_args(argv)
    if args.patience < 0:
        parser.error("--patience must be nonnegative")
    return args


def synthetic_questions(folder, relations):
    """Keep the public predicate model's templates and shortest-name rule."""
    names = {}
    for _, (entity, name) in read_rows(folder / "names.trimmed.txt", 2):
        if entity not in names or len(names[entity].split()) > len(name.split()):
            names[entity] = name
    seen = set()
    for row in questions(folder / "train.txt"):
        names[row[1]] = row[2]
        seen.add((row[1], row[3]))
    where = {"location", "place", "geographic", "region", "places"}
    who = {"composer", "people", "artist", "author", "publisher", "directed", "developer",
           "director", "lyricist", "edited", "parents", "instrumentalists", "produced",
           "manufacturer", "written", "designers", "producer"}
    path = folder / "transE_valid.txt"
    if not path.stat().st_size:  # A tiny graph may sample no extra triples.
        return
    for _, (head, _, relation) in read_rows(path, 3):
        if head not in names or (head, relation) in seen or relation not in relations:
            continue
        tokens = list(dict.fromkeys(relation.replace(".", " ").replace("_", " ").split()))
        prefix = "what is the"
        for token in tokens:
            if token in where or token in who:
                prefix = "where is" if token in where else "who is the"
                break
        yield f"{prefix} {' '.join(tokens)} of {names[head]}", relations[relation]


def prepare(task, folder, ids):
    candidates = []
    if task == "dete":
        train = [(r[5], r[6]) for r in questions(folder / "train.txt") if len(set(r[6].split())) > 1]
        dev = [(r[5], r[6]) for r in questions(folder / "valid.txt")]
    elif task == "entity":
        train = [(r[5], ids[r[1]]) for r in questions(folder / "train.txt") if r[1] in ids]
        names = get_names_for_entities(folder / "names.trimmed.txt")
        dev = []
        for r in questions(folder / "valid.txt"):
            if r[1] in ids:
                matches = [ids[mid] for mid in names.get(r[2], ()) if mid in ids]
                if len(matches) > 1:
                    candidates.append(matches)
                    dev.append((r[5], ids[r[1]]))
    else:
        train = [(r[5], ids[r[3]]) for r in questions(folder / "train.txt") if r[3] in ids]
        dev = [(r[5], ids[r[3]]) for r in questions(folder / "valid.txt") if r[3] in ids]
        train.extend(synthetic_questions(folder, ids))
    if not train:
        raise ValueError(f"No usable {task} training examples in {folder}")
    for split, rows in (("train", train), ("valid", dev)):
        if task == "dete" and split == "valid":
            continue
        with (folder / f"{task}_{split}.txt").open("w", encoding="utf-8") as f:
            for text, label in rows:
                f.write(f"{text}\t{label}\n")

    # Original vocabulary protocol uses question text from all three splits.
    texts = (text.lower() for text, _ in chain(train, dev))
    vocab = vocabulary(chain(texts, (r[5].lower() for r in questions(folder / "test.txt"))))
    tags = vocabulary(label for _, label in chain(train, dev)) if task == "dete" else None

    def numericalize(rows):
        return [(encode(text.lower(), vocab), encode(y, tags) if tags else y) for text, y in rows]

    return numericalize(train), numericalize(dev), candidates, vocab, tags


@torch.inference_mode()
def validate(task, model, dev, args, device, tags, table, candidates):
    model.eval()
    iterator = batches(dev, args.batch_size, device)
    if task == "dete":
        gold, predictions = zip(*detect(model, iterator))
        precision, recall, f1 = evaluation(gold, predictions, list(tags), type=False)
        print(f"Dev precision {precision:.6f}, recall {recall:.6f}, F1 {f1:.6f}")
        return recall

    correct = 0
    offset = 0
    for batch in iterator:
        scores = model(batch)
        if task == "pred":
            nearest = torch.cdist(scores, table).argmin(dim=1)
            correct += (nearest == batch.mid).sum().item()
        else:
            for score, gold in zip(scores.cpu(), batch.mid.tolist()):
                choices = candidates[offset]
                nearest = (table[choices] - score).square().sum(dim=1).argmin().item()
                correct += choices[nearest] == gold
                offset += 1
    accuracy = correct / len(dev)
    print(f"Dev accuracy {accuracy:.6f}")
    return accuracy


def train(task, argv=None):
    args = arguments(task, argv)
    device = setup(args)
    print(f"Training {task} on {device}")
    ids = table = None
    if task != "dete":
        ids, matrix = graph_table(args.output, task, args.embed_dim)
        # Keep the large entity matrix on CPU and transfer only selected rows.
        table = torch.from_numpy(matrix)
        if task == "pred":
            table = table.to(device)
    train_set, dev, candidates, vocab, tags = prepare(task, args.output, ids)
    del ids
    print(f"Train {len(train_set)}, dev {len(dev)}, vocabulary {len(vocab)}")
    if not dev:
        if args.epochs is None:
            raise ValueError("No eligible validation examples. Check the input or set --epochs "
                             "to train for a fixed number of epochs without validation.")
        print("No eligible validation examples. Saving the final epoch without model selection.")
    vectors = word_vectors(args.vector_cache, vocab)
    if task == "dete" and args.words_dim is not None and args.words_dim != vectors.shape[1]:
        raise ValueError("--words_dim does not match --vector_cache")
    config = Namespace(words_num=len(vocab), words_dim=vectors.shape[1], train_embed=args.train_embed,
                       hidden_size=args.hidden_size, num_layer=args.num_layer, rnn_dropout=args.rnn_dropout,
                       rnn_fc_dropout=args.rnn_fc_dropout, label=len(tags) if tags else args.embed_dim)
    if task == "dete":
        config.entity_detection_mode = args.entity_detection_mode
        prefix = args.dete_prefix
    else:
        config.qa_mode = args.qa_mode
        prefix = args.best_prefix
    output = args.output / f"{prefix}_best_model.pt"
    model = build_model(task, config)
    with torch.no_grad():
        model.embed.weight.copy_(vectors)
    del vectors
    model.to(device)
    optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad),
                                 lr=args.lr, weight_decay=args.weight_decay)
    criterion = nn.NLLLoss() if task == "dete" else nn.MSELoss()
    steps = ceil(len(train_set) / args.batch_size)
    patience = args.patience * (len(train_set) // args.batch_size // args.dev_every + 1)
    best = float("-inf")
    stale = iteration = 0
    for epoch in count(1):
        for step, batch in enumerate(batches(train_set, args.batch_size, device, shuffle=True), 1):
            iteration += 1
            model.train()
            if batch.text.numel() == 1:
                # A single one-token example has no sample variance. Use the
                # running stats only for this step, retaining affine gradients.
                for layer in model.modules():
                    if isinstance(layer, nn.BatchNorm1d):
                        layer.eval()
            optimizer.zero_grad()
            if task == "dete":
                target = batch.ed.flatten()
            elif task == "entity":
                target = table[batch.mid.cpu()].to(device)
            else:
                target = table[batch.mid]
            loss = criterion(model(batch), target)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), args.clip_gradient)
            optimizer.step()
            if iteration == 1 or iteration % args.log_every == 0:
                print(f"Epoch {epoch} step {step}/{steps} loss {loss.item():.6f}")
            final = epoch == args.epochs and step == steps
            if dev and (iteration % args.dev_every == 0 or final):
                metric = validate(task, model, dev, args, device, tags, table, candidates)
                if metric > best:
                    best, stale = metric, 0
                    save_checkpoint(output, task, model, vocab, tags)
                else:
                    stale += 1
                    if stale > patience:
                        print(f"Early stopping at epoch {epoch}, best validation score {best:.6f}")
                        return
            if final:
                if not dev:
                    save_checkpoint(output, task, model, vocab, tags)
                return
