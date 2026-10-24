import hashlib
import re
import unicodedata
from pathlib import Path
from zipfile import ZipFile

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "uci-sentiment.zip"
SOURCES = {
    "amazon": "amazon_cells_labelled.txt",
    "imdb": "imdb_labelled.txt",
    "yelp": "yelp_labelled.txt",
}
SOURCE_NAMES = {"amazon": "Amazon", "imdb": "IMDb", "yelp": "Yelp"}
SPACE = re.compile(r"\s+")


def normalize(text: str) -> str:
    return SPACE.sub(" ", unicodedata.normalize("NFKC", text)).strip()


def load_corpus(path: Path = DATASET) -> pd.DataFrame:
    records = []
    with ZipFile(path) as archive:
        members = {Path(name).name: name for name in archive.namelist()}
        for source, filename in SOURCES.items():
            contents = archive.read(members[filename]).decode("utf-8-sig")
            # The archive uses LF delimiters. IMDb also contains U+0085 inside reviews.
            for line in contents.rstrip("\n").split("\n"):
                text, separator, label = line.rpartition("\t")
                records.append((source, text if separator else line, label if separator else ""))
    return pd.DataFrame(records, columns=["source", "text", "label"])


def clean_reviews(frame: pd.DataFrame, *, labelled: bool) -> tuple[pd.DataFrame, dict]:
    required = {"source", "text", "label"} if labelled else {"source", "text"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError("Не хватает столбцов: " + ", ".join(sorted(missing)))

    cleaned = frame.loc[:, ["source", "text", "label"] if labelled else ["source", "text"]].copy()
    cleaned["source"] = cleaned["source"].fillna("").astype(str).map(normalize).str.casefold()
    cleaned["source"] = cleaned["source"].replace("", "unknown")
    cleaned["text"] = cleaned["text"].fillna("").astype(str).map(normalize)
    empty = cleaned["text"].eq("")
    cleaned = cleaned.loc[~empty].copy()
    cleaned["text_key"] = cleaned["text"].str.casefold()
    audit = {"input": len(frame), "empty_text": int(empty.sum()), "invalid_label": 0, "conflict": 0}

    if labelled:
        labels = cleaned["label"].astype(str).str.strip()
        valid = labels.isin(["0", "1"])
        audit["invalid_label"] = int((~valid).sum())
        cleaned = cleaned.loc[valid].copy()
        cleaned["label"] = labels[valid].astype(int)
        conflict = cleaned.groupby("text_key")["label"].transform("nunique").gt(1)
        audit["conflict"] = int(conflict.sum())
        cleaned = cleaned.loc[~conflict].copy()

    # For training, deduplicate across domains before splitting to prevent leakage.
    # For uploads, preserve the same review when it appears in different channels.
    subset = ["text_key"] if labelled else ["source", "text_key"]
    unique = cleaned.drop_duplicates(subset=subset).copy()
    audit["duplicate"] = len(cleaned) - len(unique)
    audit["output"] = len(unique)
    unique["review_id"] = [
        hashlib.sha256(f"{source}\0{key}".encode()).hexdigest()
        for source, key in zip(unique["source"], unique.pop("text_key"), strict=True)
    ]
    return unique.reset_index(drop=True), audit
