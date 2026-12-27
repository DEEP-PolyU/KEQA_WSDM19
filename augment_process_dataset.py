"""Link names to question tokens and write the KEQA train, validation and test TSVs."""

import argparse
from pathlib import Path

from fuzzywuzzy import fuzz, process

from trim_names import read_rows
from util import processed_text, www2fb


def get_indices(src_list, pattern_list):
    size = len(pattern_list)
    if size:
        for start in range(len(src_list) - size + 1):
            if src_list[start:start + size] == pattern_list:
                return range(start, start + size)
    return None


def get_ngram(tokens):
    ngram = []
    for size in range(1, len(tokens) + 1):
        for start in range(len(tokens) - size + 1):
            ngram.append((" ".join(tokens[start:start + size]), start, start + size))
    return ngram


def reverseLinking(sent, text_candidate):
    tokens = sent.split()
    label = ["O"] * len(tokens)
    if not tokens or not text_candidate:
        return "<UNK>", " ".join(label), False

    # Try longer aliases first. A match must span complete tokens.
    for text in sorted(text_candidate, key=len, reverse=True):
        indices = get_indices(tokens, text.split())
        if indices is not None:
            exact_match = True
            break
    else:
        match = process.extractOne(sent, text_candidate, scorer=fuzz.partial_ratio)
        if match is None:
            return "<UNK>", " ".join(label), False
        # Compare the n-gram string to the alias itself, not a list of words.
        alias, _ = match
        _, start, end = max(get_ngram(tokens), key=lambda gram: fuzz.ratio(gram[0], alias))
        indices = range(start, end)
        exact_match = False

    for i in indices:
        label[i] = "I"
    return " ".join(tokens[i] for i in indices), " ".join(label), exact_match


def augment_dataset(datadir, outdir):
    datadir, outdir = Path(datadir), Path(outdir)
    names_map = {}
    for _, (entity, literal) in read_rows(outdir / "names.trimmed.txt", 2):
        names_map.setdefault(entity, []).append(literal.strip())

    entiset = set()
    predset = set()
    wordset = set()
    for split in ("train", "valid", "test"):
        source = datadir / f"annotated_fb_data_{split}.txt"
        target = outdir / f"{split}.txt"
        total_exact = 0
        print(f"Reading from {source}")
        with target.open("w", encoding="utf-8") as outfile:
            for lineid, items in read_rows(source, 4):
                subject, predicate, obj = map(www2fb, items[:3])
                question = processed_text(items[3])
                if not question:
                    raise ValueError(f"{source}:{lineid}: question is empty after tokenization")
                entiset.update((subject, obj))
                predset.add(predicate)
                wordset.update(question.split())
                name, label, exact = reverseLinking(question, names_map.get(subject))
                total_exact += exact
                outfile.write(f"{lineid}\t{subject}\t{name}\t{predicate}\t{obj}\t{question}\t{label}\n")
        print(f"Exact Match Entity: {total_exact} out of {lineid} ({total_exact / lineid:.4f})")
        print(f"Wrote to {target}")
    print(f"Total entities {len(entiset)}")
    print(f"Total predicates {len(predset)}")
    print(f"Total words {len(wordset)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Add line IDs, entity names and token labels to SimpleQuestions")
    parser.add_argument("-d", "--dataset", required=True, help="directory containing annotated_fb_data_*")
    parser.add_argument("-o", "--output", default="preprocess", help="directory containing names.trimmed.txt")
    args = parser.parse_args()
    augment_dataset(args.dataset, args.output)
