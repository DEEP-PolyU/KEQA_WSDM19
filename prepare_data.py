"""Install the original SimpleQuestions and KG files from local ZIPs or Dropbox."""

from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile

DATA = ("annotated_fb_data_train.txt", "annotated_fb_data_valid.txt", "annotated_fb_data_test.txt",
        "freebase-FB2M.txt", "FB5M.name.txt", "sq_glove300d.pt")
KG = ("entities_emb.bin", "predicates_emb.bin", "entity2id.txt", "relation2id.txt")


def install(name, link, destination, files):
    destination = Path(destination)
    present = [f for f in files if (destination / f).is_file()]
    if len(present) == len(files):
        return
    if name == "KGembed" and present:
        raise SystemExit(f"Incomplete KG files in {destination}. Supply both ID maps and both .bin "
                         "files from the same release, or use a fresh preprocess directory.")
    archive = Path(f"{name}.zip")
    destination.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=destination) as temp:
        temp = Path(temp)
        if not archive.is_file():
            if not shutil.which("curl"):
                raise SystemExit(f"Install curl or place {archive} in the project directory.")
            url = f"https://www.dropbox.com/s/{link}/{archive.name}?dl=1"
            archive = temp / archive.name
            print(f"Downloading {archive.name}...", flush=True)
            subprocess.run(["curl", "--fail", "--location", "--retry", "2", "--proto", "=https",
                            "--output", str(archive), url], check=True)
        # Extract only the named regular files. Skip the unused FB5M graph and macOS metadata.
        with ZipFile(archive) as z:
            for filename in files:
                if filename in present:
                    continue
                with z.open(f"{name}/{filename}") as src, (temp / filename).open("wb") as out:
                    shutil.copyfileobj(src, out)
        for filename in files:
            if filename not in present:
                (temp / filename).replace(destination / filename)


if __name__ == "__main__":
    install("data", "9lxudhdfpfkihr1", "data", DATA)
    install("KGembed", "o5hd8lnr5c0l6hj", "preprocess", KG)
