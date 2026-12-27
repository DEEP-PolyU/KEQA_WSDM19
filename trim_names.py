"""Select Freebase names and triples for SimpleQuestions."""

import argparse
from pathlib import Path
import random

from util import clean_uri, processed_text, www2fb


def read_rows(path, columns):
    """Read required TSV fields without dropping empty edge fields."""
    count = 0
    with open(path, encoding="utf-8") as source:
        for count, line in enumerate(source, 1):
            fields = line.rstrip("\r\n").split("\t")
            if len(fields) != columns or not all(field.strip() for field in fields):
                raise ValueError(f"{path}:{count}: expected {columns} nonempty tab-separated fields")
            yield count, fields
    if not count:
        raise ValueError(f"{path}: empty input file")


def get_fb_mids_set(cleanfile, fbsubset):
    print("Getting all head MIDs in the Freebase subset...")
    lines_seen = set()
    mids = set()
    with open(cleanfile, "w", encoding="utf-8") as outfile:
        for number, (head, predicate, tails) in read_rows(fbsubset, 3):
            if number % 1_000_000 == 0:
                print(f"line: {number}")
            entity = www2fb(head)
            line = f"{entity}\t{www2fb(tails)}\t{www2fb(predicate)}\n"
            if line not in lines_seen:
                mids.add(entity)
                outfile.write(line)
                lines_seen.add(line)
    return mids


def findsetgrams(dataset):
    grams = set()
    ground = set()
    whhowset = [{'what', 'how', 'where', 'who', 'which', 'whom'},
                {'in which', 'what is', "what 's", 'what are', 'what was', 'what were', 'where is', 'where are',
                 'where was', 'where were', 'who is', 'who was', 'who are', 'how is', 'what did'},
                {'what kind of', 'what kinds of', 'what type of', 'what types of', 'what sort of'}]
    for split in ("valid", "test"):
        path = Path(dataset) / f"annotated_fb_data_{split}.txt"
        for _, items in read_rows(path, 4):
            ground.add(www2fb(items[0]))
            question = processed_text(items[3]).split()
            if len(question) > 2:
                for j in range(3, 0, -1):
                    if ' '.join(question[:j]) in whhowset[j - 1]:
                        del question[:j]
            for size in range(1, len(question) + 1):
                for start in range(len(question) - size + 1):
                    grams.add(' '.join(question[start:start + size]))
    return grams, ground


def preserve_maps(output):
    # IDs must match the row order of the pretrained binary matrices.
    maps = ("entity2id.txt", "relation2id.txt")
    binaries = ("entities_emb.bin", "predicates_emb.bin")
    present = {name for name in maps + binaries if (output / name).is_file()}
    if not present or present == set(maps):
        return False  # A scratch run without pretrained embeddings.
    missing = sorted(set(maps + binaries) - present)
    if missing:
        raise ValueError(f"Incomplete KG files in {output}. Missing {', '.join(missing)}. "
                         "Restore the matching maps and embeddings or use a fresh output directory.")
    return True


def get_all_entity_mids(fbpath, entiset, output, seed=3435):
    output = Path(output)
    keep_ids = preserve_maps(output)
    rng = random.Random(seed)
    mids = set()
    relations = set()
    with (
        (output / "transE_train.txt").open("w", encoding="utf-8") as trainfile,
        (output / "transE_valid.txt").open("w", encoding="utf-8") as validfile,
        (output / "transE_test.txt").open("w", encoding="utf-8") as testfile,
    ):
        for number, (head, tails, predicate) in read_rows(fbpath, 3):
            if number % 1_000_000 == 0:
                print(f"line: {number}")
            if head not in entiset:
                continue
            # The original TransE input uses the first tail of each fact.
            tail = tails.split()[0]
            relations.add(predicate)
            mids.update((head, tail))
            triple = f"{head}\t{tail}\t{predicate}\n"
            trainfile.write(triple)
            sample = rng.randrange(10)
            if sample == 0:
                validfile.write(triple)
            elif sample == 1:
                testfile.write(triple)
    if not mids:
        raise ValueError(f"{fbpath}: no triples matched the selected head entities")
    print(f"Number of entities in transE_*: {len(mids)}")
    print(f"Number of predicates in transE_*: {len(relations)}")
    if keep_ids:
        print("Keeping existing ID maps paired with the KG embeddings.")
        return
    for filename, values in (("entity2id.txt", mids), ("relation2id.txt", relations)):
        with (output / filename).open("w", encoding="utf-8") as outfile:
            for index, value in enumerate(sorted(values)):
                outfile.write(f"{value}\t{index}\n")


def main():
    parser = argparse.ArgumentParser(description="Preprocess the questions to match Freebase")
    parser.add_argument("-n", "--names", required=True, help="path to the names file (from CFO)")
    parser.add_argument("-f", "--fbsubset", required=True, help="path to Freebase subset file")
    parser.add_argument("-d", "--dataset", type=Path, default=Path("data"), help="directory containing annotated_fb_data_*")
    parser.add_argument("-o", "--output", type=Path, default=Path("preprocess"), help="output directory for new dataset")
    parser.add_argument("--seed", type=int, default=3435, help="seed for sampling TransE validation and test triples")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    preserve_maps(args.output)  # Check before replacing any processed data.

    cleanfile = args.output / "cleanedFB.txt"
    fb_mids = get_fb_mids_set(cleanfile, args.fbsubset)
    gramset, groundset = findsetgrams(args.dataset)
    trainfile = args.dataset / "annotated_fb_data_train.txt"
    entiset = {www2fb(items[0]) for _, items in read_rows(trainfile, 4)}

    print("Selecting head entities based on questions...")
    skipped = written = 0
    with (
        open(args.names, encoding="utf-8") as source,
        (args.output / "names.trimmed.txt").open("w", encoding="utf-8") as outfile,
    ):
        for number, line in enumerate(source, 1):
            if number % 1_000_000 == 0:
                print(f"line: {number}")
            # FB5M can include trailing language and metadata columns.
            items = line.rstrip("\r\n").split("\t")
            if len(items) < 3 or not items[0].strip() or not items[1].strip():
                raise ValueError(f"{args.names}:{number}: expected an entity, attribute and name column")
            entity = www2fb(clean_uri(items[0]))
            if entity in fb_mids:
                name = processed_text(clean_uri(items[2]))
                if not name:
                    skipped += 1
                elif entity in entiset or name in gramset:
                    entiset.add(entity)
                    outfile.write(f"{entity}\t{name}\n")
                    written += 1
    if skipped:
        print(f"Skipped {skipped} empty name literals")
    if not written:
        raise ValueError(f"{args.names}: no usable names matched the selected Freebase entities")
    print(f"Selected {len(entiset)} head entities")
    print(f"Recall of head entity selection: {len(groundset & entiset) / len(groundset)}")
    get_all_entity_mids(cleanfile, entiset, args.output, args.seed)


if __name__ == "__main__":
    main()
