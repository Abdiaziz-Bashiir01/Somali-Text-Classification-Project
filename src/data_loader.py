"""Load the official Somali MasakhaNEWS train/validation/test splits."""
from datasets import load_dataset
import pandas as pd

DATASET_FILES = {
    "train": "https://huggingface.co/datasets/masakhane/masakhanews/resolve/main/data/som/train.tsv",
    "validation": "https://huggingface.co/datasets/masakhane/masakhanews/resolve/main/data/som/dev.tsv",
    "test": "https://huggingface.co/datasets/masakhane/masakhanews/resolve/main/data/som/test.tsv",
}
LABEL_NAMES = ("business", "entertainment", "health", "politics", "religion", "sports", "technology")


def _label_name(value):
    if pd.isna(value):
        raise ValueError("MasakhaNEWS contains a missing label.")
    if isinstance(value, str) and value.strip().lower() in LABEL_NAMES:
        return value.strip().lower()
    try:
        label_id = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Unrecognized MasakhaNEWS label: {value!r}") from exc
    if label_id < 0 or label_id >= len(LABEL_NAMES):
        raise ValueError(f"Label ID is outside the documented range: {label_id}")
    return LABEL_NAMES[label_id]


def load_masakhanews():
    """Return official train, validation and test splits as DataFrames."""
    dataset = load_dataset("csv", data_files=DATASET_FILES, delimiter="\t")
    splits = {}

    for split_name in ("train", "validation", "test"):
        frame = dataset[split_name].to_pandas()
        if "label" not in frame.columns:
            raise ValueError(f"The {split_name} split has no label column.")

        if "headline_text" in frame.columns:
            text = frame["headline_text"]
        else:
            headline = frame.get("headline", pd.Series("", index=frame.index))
            body = frame.get("text", pd.Series("", index=frame.index))
            text = headline.fillna("").astype(str) + " " + body.fillna("").astype(str)

        frame = frame.copy()
        frame["text"] = text.fillna("").astype(str).str.strip()
        frame["label"] = frame["label"].map(_label_name)

        empty_text = frame["text"].eq("")
        if empty_text.any():
            raise ValueError(
                f"The {split_name} split contains {int(empty_text.sum())} empty-text records."
            )
        splits[split_name] = frame[["text", "label"]].reset_index(drop=True)

    return splits
