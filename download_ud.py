import os
import urllib.request

UD_FILES = {
    "UD_English-EWT": {
        "base_url": "https://raw.githubusercontent.com/UniversalDependencies/UD_English-EWT/master",
        "files": [
            "en_ewt-ud-train.conllu",
            "en_ewt-ud-dev.conllu",
            "en_ewt-ud-test.conllu",
        ],
    },
    "UD_Russian-GSD": {
        "base_url": "https://raw.githubusercontent.com/UniversalDependencies/UD_Russian-GSD/master",
        "files": [
            "ru_gsd-ud-train.conllu",
            "ru_gsd-ud-dev.conllu",
            "ru_gsd-ud-test.conllu",
        ],
    },
}


def download_ud_datasets(dest_root: str = "./data") -> None:
    """Download UD_English-EWT and UD_Russian-GSD .conllu splits."""
    for treebank, spec in UD_FILES.items():
        out_dir = os.path.join(dest_root, treebank)
        os.makedirs(out_dir, exist_ok=True)
        for fname in spec["files"]:
            url = f"{spec['base_url']}/{fname}"
            out_path = os.path.join(out_dir, fname)
            print(f"Downloading {url} -> {out_path}")
            urllib.request.urlretrieve(url, out_path)
    print("Done downloading UD datasets.")


if __name__ == "__main__":
    download_ud_datasets(r"..\data")
