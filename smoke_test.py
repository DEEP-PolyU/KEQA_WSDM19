"""Offline CPU checks. All inputs, model files and outputs live in a temporary directory."""

from argparse import Namespace
from pathlib import Path
from unittest.mock import patch
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch

from augment_process_dataset import augment_dataset, get_indices, reverseLinking
from evaluation import get_span
from keqa import graph_table, load_checkpoint, setup, vocabulary
from test_main import accuracies, main, match_names, nearest_entities
from training import train
from trim_names import preserve_maps


def check_edges(folder):
    assert get_indices(["a"], ["a", "b"]) is None
    assert reverseLinking("who is black cat ?", ["the black cat"])[0] == "black cat"
    assert get_span([0, 1, 1], ["I-A", "I-B"], True) == [(0, 3, "B")]
    assert match_names("what is the name of b".split(), [(1, 2)], {}, set())[2] == "the name of b"
    assert list(vocabulary(["b a a z"])) == ["<unk>", "<pad>", "a", "b", "z"]
    with patch("torch.cuda.is_available", return_value=False):
        assert setup(Namespace(seed=1, no_cuda=False, gpu=0)).type == "cpu"
    assert setup(Namespace(seed=1, no_cuda=False, gpu=-1)).type == "cpu"
    assert setup(Namespace(seed=1, no_cuda=True, gpu=0)).type == "cpu"

    triples = folder / "facts.txt"
    triples.write_text("h\tt1 t2\tr\nh\tt3\tr\n", encoding="utf-8")
    rows = [["1", "h", "name", "r", tail] for tail in ("t1", "t2", "t3")]
    assert accuracies(rows, [("h", "r")] * 3, triples) == (1., 1., 1.)
    assert accuracies(rows, [None] * 3, triples) == (0., 0., 0.)

    rng = np.random.default_rng(13)
    matrix = rng.normal(size=(91, 7)).astype("float32")
    queries = rng.normal(size=(137, 7))
    truth = ((queries[:, None] - matrix) ** 2).sum(axis=2).argsort(axis=1)
    np.testing.assert_array_equal(nearest_entities(queries, matrix, block=15), truth[:, :40])
    assert nearest_entities(queries[:0], matrix).shape == (0, 40)
    assert nearest_entities(queries[:1], matrix[:3]).shape == (1, 3)


def check_pipeline(folder):
    raw, out = folder / "data", folder / "preprocess"
    raw.mkdir()
    names = raw / "FB5M.name.txt"
    names.write_text('<fb:m.a>\t<fb:type.object.name>\t"alpha"\t.\n'
                     '<fb:m.b>\t<fb:type.object.name>\t"alpha"\t.\n', encoding="utf-8")
    graph = raw / "freebase-FB2M.txt"
    graph.write_text("m.a\tr.one\tm.t\nm.b\tr.two\tm.t\n", encoding="utf-8")
    examples = ("m.a\tr.one\tm.t\twhat is alpha\n"
                "m.b\tr.two\tm.t\twho wrote alpha today\n"
                "m.a\tr.one\tm.t\twhat is alpha\n")
    for split in ("train", "valid", "test"):
        sample = examples
        if split == "train":
            sample += "m.b\tr.two\tm.t\talpha\n"  # one-token singleton for BatchNorm
        (raw / f"annotated_fb_data_{split}.txt").write_text(sample, encoding="utf-8")
    trim = [sys.executable, str(Path(__file__).with_name("trim_names.py")),
            "-d", str(raw), "-n", str(names), "-f", str(graph), "-o", str(out)]
    subprocess.run(trim, check=True)
    augment_dataset(raw, out)
    # Deliberately use a different order from the generated scratch IDs.
    (out / "entity2id.txt").write_text("m.a\t1\nm.b\t0\nm.t\t2\n", encoding="utf-8")
    np.eye(3, dtype="float32").tofile(out / "entities_emb.bin")
    try:
        preserve_maps(out)
    except ValueError:
        pass
    else:
        raise AssertionError("Incomplete KG embeddings accepted")
    np.eye(2, 3, dtype="float32").tofile(out / "predicates_emb.bin")
    subprocess.run(trim, check=True)
    assert graph_table(out, "entity", 3)[0]["m.a"] == 1
    try:
        graph_table(out, "entity", 4)
    except ValueError:
        pass
    else:
        raise AssertionError("Incorrect embedding width accepted")

    cache = raw / "vectors.pt"
    torch.save(({"alpha": 0}, torch.ones(1, 5), 5), cache)
    stops = raw / "stopwords.txt"
    stops.write_text("what is who today", encoding="utf-8")
    options = ["--output", str(out), "--vector_cache", str(cache), "--batch_size", "2",
               "--epochs", "1", "--no_cuda", "--fix_embed", "--hidden_size", "4"]
    for task in ("dete", "entity", "pred"):
        flags = ["--entity_detection_mode", "LSTM"] if task == "dete" else ["--qa_mode", "GRU", "--embed_dim", "3"]
        if task != "dete":
            flags += ["--batch_size", "1"]
        train(task, options + flags)
        model, vocab, _ = load_checkpoint(out / f"{task}_best_model.pt", task, "cpu")
        assert "alpha" in vocab and not model.embed.weight.requires_grad

    result = main(["--output", str(out), "--batch_size", "2", "--embed_dim", "3",
                   "--names", str(names), "--stopwords", str(stops), "--gpu", "-1"])
    assert all(0 <= score <= 1 for score in result)
    assert result[0] == result[2]  # Every valid fact here has one correct tail.


if __name__ == "__main__":
    torch.set_num_threads(1)
    with TemporaryDirectory() as temp:
        check_edges(Path(temp))
        check_pipeline(Path(temp))
    print("PASS: preprocessing, CPU training, reload, joint prediction and regression checks.")
