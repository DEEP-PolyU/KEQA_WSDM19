"""Shared data, device and model I/O for the three KEQA stages."""

from argparse import ArgumentTypeError, Namespace
from collections import Counter
from pathlib import Path
import random

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from embedding import EmbedVector
from entity_detection import EntityDetection
from trim_names import read_rows


def positive(value):
    n = int(value)
    if n <= 0:
        raise ArgumentTypeError("expected a positive integer")
    return n


def common_options(parser, batch_size=16):
    parser.add_argument("--gpu", type=int, default=0, help="CUDA device index, -1 for CPU")
    parser.add_argument("--no_cuda", action="store_true", help="force CPU")
    parser.add_argument("--batch_size", type=positive, default=batch_size)
    parser.add_argument("--seed", type=int, default=3435)
    parser.add_argument("--output", type=Path, default=Path("preprocess"))


def setup(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = True
    if args.no_cuda or args.gpu < 0 or not torch.cuda.is_available():
        return torch.device("cpu")
    if args.gpu >= torch.cuda.device_count():
        raise ValueError(f"CUDA device {args.gpu} is unavailable")
    return torch.device("cuda", args.gpu)


def questions(path):
    for number, row in read_rows(path, 7):
        if len(row[5].split()) != len(row[6].split()):
            raise ValueError(f"{path}:{number}: word and tag counts differ")
        yield row


def vocabulary(sequences):
    """Legacy Field order: reserved tokens, descending count, alphabetic ties."""
    counts = Counter(token for seq in sequences for token in seq.split())
    words = ["<unk>", "<pad>"]
    for token in words:
        counts.pop(token, None)
    words.extend(sorted(counts, key=lambda t: (-counts[t], t)))
    return {word: i for i, word in enumerate(words)}


def encode(text, vocab):
    return torch.tensor([vocab.get(w, 0) for w in text.split()], dtype=torch.long)


def batches(examples, size, device, shuffle=False):
    # Keep time-major layout, right padding and original evaluation order.
    order = list(range(len(examples)))
    if shuffle:
        random.shuffle(order)
    for start in range(0, len(order), size):
        rows = [examples[i] for i in order[start:start + size]]
        text = pad_sequence([row[0] for row in rows], padding_value=1).to(device)
        batch = Namespace(text=text)
        if rows[0][1] is not None:
            targets = [row[1] for row in rows]
            if isinstance(targets[0], torch.Tensor):
                batch.ed = pad_sequence(targets, padding_value=1).to(device)
            else:
                batch.mid = torch.tensor(targets, dtype=torch.long, device=device)
        yield batch


def word_vectors(path, vocab):
    stoi, vectors, dim = torch.load(path, map_location="cpu", weights_only=True)
    if vectors.ndim != 2 or vectors.shape[1] != dim:
        raise ValueError(f"{path}: invalid word vector dimensions")
    result = torch.empty(len(vocab), dim)
    matched = 0
    for word, i in vocab.items():
        if word in stoi:
            result[i].copy_(vectors[stoi[word]])
            matched += 1
        else:
            result[i].uniform_(-0.25, 0.25)
    print(f"Matched {matched}/{len(vocab)} word vectors")
    return result


def graph_table(folder, kind, dim):
    stem, binary = {"entity": ("entity", "entities"), "pred": ("relation", "predicates")}[kind]
    path = folder / f"{stem}2id.txt"
    ids = {}
    for number, (name, index) in read_rows(path, 2):
        if name in ids:
            raise ValueError(f"{path}:{number}: duplicate identifier {name}")
        ids[name] = int(index)
    if min(ids.values()) != 0 or max(ids.values()) != len(ids)-1 or len(set(ids.values())) != len(ids):
        raise ValueError(f"{path}: expected distinct IDs from 0 to {len(ids) - 1}")
    file = folder / f"{binary}_emb.bin"
    if file.stat().st_size != len(ids) * dim * np.dtype(np.float32).itemsize:
        raise ValueError(f"{file}: expected {len(ids)} rows of {dim} float32 values. "
                         "Check --embed_dim and the paired ID map.")
    # Read only the pages used by the batch. Copy-on-write never changes the file.
    return ids, np.memmap(file, dtype=np.float32, mode="c", shape=(len(ids), dim))


def build_model(task, config):
    return EntityDetection(config) if task == "dete" else EmbedVector(config)


def save_checkpoint(path, task, model, vocab, tags):
    torch.save({"task": task, "config": vars(model.config), "vocab": vocab, "tags": tags,
                "state_dict": model.state_dict()}, path)


def load_checkpoint(path, task, device):
    snapshot = torch.load(path, map_location="cpu", weights_only=True)
    if snapshot["task"] != task:
        raise ValueError(f"Expected a {task} checkpoint at {path}")
    model = build_model(task, Namespace(**snapshot["config"]))
    model.load_state_dict(snapshot["state_dict"])
    return model.to(device).eval(), snapshot["vocab"], snapshot["tags"]


@torch.inference_mode()
def detect(model, iterator):
    for batch in iterator:
        prediction = model(batch).argmax(dim=1).reshape_as(batch.text)
        prediction.masked_fill_(batch.text == 1, 1)
        yield batch.ed.T.cpu().tolist(), prediction.T.cpu().tolist()
