"""Joint KEQA prediction and evaluation on SimpleQuestions."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from fuzzywuzzy import fuzz
from nltk.corpus import stopwords

from evaluation import evaluation, get_names_for_entities, get_span
from keqa import (batches, common_options, detect, encode, graph_table, load_checkpoint,
                  positive, questions, setup)
from trim_names import read_rows
from util import clean_uri, processed_text, www2fb


PREFIXES = [
    {"what", "how", "where", "who", "which", "whom"},
    {"in which", "what is", "what 's", "what are", "what was", "what were", "where is", "where are",
     "where was", "where were", "who is", "who was", "who are", "how is", "what did"},
    {"what kind of", "what kinds of", "what type of", "what types of", "what sort of"},
]


def arguments(argv):
    parser = ArgumentParser(description="Joint prediction")
    common_options(parser)
    parser.add_argument("--embed_dim", type=positive, default=250)
    parser.add_argument("--dete_model", default="dete_best_model.pt")
    parser.add_argument("--entity_model", default="entity_best_model.pt")
    parser.add_argument("--pred_model", default="pred_best_model.pt")
    parser.add_argument("--names", type=Path, default=Path("data/FB5M.name.txt"))
    parser.add_argument("--stopwords", type=Path, help="optional local English stopword list")
    return parser.parse_args(argv)


@torch.inference_mode()
def predict(task, rows, args, device):
    path = args.output / getattr(args, task + "_model")
    model, vocab, tags = load_checkpoint(path, task, device)
    examples = [(encode(row[5].lower(), vocab), encode(row[6], tags) if tags else None) for row in rows]
    iterator = batches(examples, args.batch_size, device)
    if task == "dete":
        gold, answers = zip(*detect(model, iterator))
        labels = list(tags)
        p, r, f = evaluation(gold, answers, labels, type=False)
        print(f"Test precision {p:.6f}, recall {r:.6f}, F1 {f:.6f}")
        return [get_span(seq, labels, type=False) for batch in answers for seq in batch]
    if model.config.label != args.embed_dim:
        raise ValueError(f"{path}: output width does not match --embed_dim")
    return torch.cat([model(batch).cpu() for batch in iterator]).numpy().astype(np.float64)


def match_names(question, spans, names, pool):
    """Try detected spans first, then use the original n-gram and trimming rules."""
    groups = []
    matches = []
    start = end = 0
    for start, end in spans:
        tokens = question[start:end]
        groups.append(tokens)
        name = " ".join(tokens)
        if name in names:
            matches.append(name)
    removed = 0
    if len(question) > 2:
        for n in range(3, 0, -1):
            if " ".join(question[:n]) in PREFIXES[n - 1]:
                removed += n
                question = question[n:]
    # Spans refer to the original sentence. Overlapping the prefix must not
    # introduce negative slices that duplicate tokens.
    filtered = " ".join(question[:max(0, start - removed)] + question[max(0, end - removed):])
    if matches:
        return matches, " ".join(matches), filtered
    for tokens in groups + [question]:
        grams = (" ".join(tokens[i:i+n]) for n in range(len(tokens) - 1, 1, -1)
                 for i in range(len(tokens) - n + 1))
        gram = next((value for value in grams if value in names), None)
        if gram:
            matches.append(gram)
        for i, token in enumerate(tokens):
            if token not in pool:
                tokens = tokens[i:]
                break
        if " ".join(tokens) in names:
            matches.append(" ".join(tokens))
        for i in reversed(range(len(tokens))):
            if tokens[i] not in pool:
                tokens = tokens[:i+1]
                break
        if " ".join(tokens) in names:
            matches.append(" ".join(tokens))
    return matches, " ".join(question), filtered


def name_candidates(rows, spans, folder, entities, pool):
    names = get_names_for_entities(folder / "names.trimmed.txt")
    for split in ["train", "valid"]:
        for row in questions(folder / f"{split}.txt"):
            if row[2] != "<UNK>" and row[1] in entities:
                names.setdefault(row[2], []).append(row[1])
    candidates, detected, filtered = [], [], []
    for row, span in zip(rows, spans, strict=True):
        matches, text, rest = match_names(row[5].lower().split(), span, names, pool)
        candidates.append(sorted({(mid, name) for name in matches for mid in names[name] if mid in entities}))
        detected.append(text)
        filtered.append(rest)
    return candidates, detected, filtered


def topic_names(path, candidates):
    by_mid = defaultdict(set)
    for group in candidates:
        for mid, alias in group:
            by_mid[mid].add(alias)
    topics = set()
    if not by_mid:
        return topics
    with path.open(encoding="utf-8") as source:
        for number, line in enumerate(source, 1):
            items = line.rstrip("\r\n").split("\t")
            if len(items) < 3:
                raise ValueError(f"{path}:{number}: expected a Freebase name triple")
            if items[1] == "<fb:type.object.name>":
                mid = www2fb(clean_uri(items[0]))
                if mid in by_mid:
                    alias = processed_text(clean_uri(items[2]))
                    if alias in by_mid[mid]:
                        topics.add((mid, alias))
    return topics


def nearest_entities(queries, matrix, k=40, block=16384):
    """Exact squared Euclidean top-k with bounded memory, including an empty query set."""
    k = min(k, len(matrix))
    if not len(queries):
        return np.empty((0, k), dtype=np.int64)
    # Only compare 128 questions with one block of entity vectors at a time.
    best = np.full((len(queries), k), np.inf)
    indices = np.full((len(queries), k), -1, dtype=np.int64)
    queries = np.asarray(queries, dtype=np.float64)
    for start in range(0, len(matrix), block):
        vectors = np.asarray(matrix[start:start+block], dtype=np.float64)
        norms = np.einsum("ij,ij->i", vectors, vectors)
        for base in range(0, len(queries), 128):
            section = slice(base, base + 128)
            # The squared query norm is constant across all entities.
            distances = norms - 2 * (queries[section] @ vectors.T)
            scores = np.concatenate((best[section], distances), axis=1)
            keep = np.argpartition(scores, k - 1, axis=1)[:, :k]
            previous = np.take_along_axis(indices[section], keep.clip(max=k-1), axis=1)
            indices[section] = np.where(keep < k, previous, start + keep - k)
            best[section] = np.take_along_axis(scores, keep, axis=1)
    return np.take_along_axis(indices, best.argsort(axis=1), axis=1)


def reachable(path, candidates, relations):
    heads = {mid for group in candidates for mid, _ in group}
    result = defaultdict(set)
    for _, (head, _, relation) in read_rows(path, 3):
        if head in heads and relation in relations:
            result[head].add(relation)
    return {mid: sorted(choices) for mid, choices in result.items()}


def score_facts(group, text, filtered, topics, reach, head, pred, entities, relations, embs, rels):
    # Public KEQA weights, distance terms and lexical bonuses.
    best = float("inf")
    fact = None
    for mid, name in group:
        entity = embs[entities[mid]]
        mid_score = np.linalg.norm(entity - head)
        name_score = -0.003 * fuzz.ratio(name, text) if name is not None else 0.0
        if (mid, name) in topics:
            name_score -= 0.18
        for relation in reach.get(mid, ()):
            vector = rels[relations[relation]]
            words = relation.replace(".", " ").replace("_", " ")
            rel_score = np.linalg.norm(vector - pred) - 0.017 * fuzz.ratio(words, filtered)
            tail_score = np.linalg.norm(vector + entity - head - pred)
            score = 0.39 * mid_score + rel_score + 0.43 * tail_score + name_score
            if score < best:
                best, fact = score, (mid, relation)
    return fact


def accuracies(rows, facts, path):
    # Several questions can predict the same (head, relation), with multiple tails.
    tails = {fact: set() for fact in facts if fact is not None}
    for _, (head, objects, relation) in read_rows(path, 3):
        if (head, relation) in tails:
            tails[head, relation].update(objects.split())
    head_hits = correct = all_hits = 0
    for row, fact in zip(rows, facts, strict=True):
        if fact is not None and row[1] == fact[0]:
            head_hits += 1
            if row[3] == fact[1]:
                correct += 1
                all_hits += row[4] in tails[fact]
    return correct / len(rows), head_hits / len(rows), all_hits / len(rows)


def main(argv=None):
    args = arguments(argv)
    device = setup(args)
    if args.stopwords:
        pool = set(args.stopwords.read_text(encoding="utf-8").split())
    else:
        try:
            pool = set(stopwords.words("english"))
        except LookupError:
            raise SystemExit("Install the English stopwords with python -m nltk.downloader stopwords "
                             "or supply --stopwords FILE.") from None
    folder = args.output
    rows = list(questions(folder / "test.txt"))
    print(f"Evaluating {len(rows)} questions on {device}")
    spans = predict("dete", rows, args, device)
    heads = predict("entity", rows, args, device)
    preds = predict("pred", rows, args, device)
    entities, embs = graph_table(folder, "entity", args.embed_dim)
    relations, rels = graph_table(folder, "pred", args.embed_dim)
    pool.add("'s")
    for relation in relations:
        pool.update(relation.replace(".", " ").replace("_", " ").split())
    groups, detected, filtered = name_candidates(rows, spans, folder, entities, pool)
    topics = topic_names(args.names, groups)
    missing = [i for i, group in enumerate(groups) if not group]
    print(f"{len(missing)} out of {len(rows)} nonmatching names, matching accuracy: {1-len(missing)/len(rows)}")
    if missing:
        by_id = {i: mid for mid, i in entities.items()}
        for i, nearest in zip(missing, nearest_entities(heads[missing], embs), strict=True):
            groups[i] = [(by_id[j], None) for j in nearest]
    unique = [{mid for mid, _ in group} for group in groups]
    recall = sum(row[1] in group for row, group in zip(rows, unique)) / len(rows)
    print(f"recall of head entity prediction: {recall}, num of mids per example {sum(map(len, unique))/len(rows)}")
    reach = reachable(folder / "transE_train.txt", groups, relations)
    facts = [score_facts(group, detected[i], filtered[i], topics, reach, heads[i], preds[i],
                         entities, relations, embs, rels) for i, group in enumerate(groups)]
    result = accuracies(rows, facts, folder / "cleanedFB.txt")
    print("final accuracy: {}, head acc {}, all acc {}".format(*result))
    return result


if __name__ == "__main__":
    main()
