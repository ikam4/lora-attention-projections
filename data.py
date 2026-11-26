from collections import defaultdict

from datasets import load_dataset
from huggingface_hub import hf_hub_download
from sklearn.model_selection import train_test_split

DATASET = "stanfordnlp/sst2"
DATASET_REVISION = "8d51e7e4887a4caaa95b3fbebbf53c0490b58bbb"
SPLIT_SEED = 42
MAX_LENGTH = 128


def sentence_key(sentence):
    return " ".join(sentence.casefold().split())


def select_indices(official_train, holdout_sentences, train_size, dev_size):
    holdout_keys = {sentence_key(sentence) for sentence in holdout_sentences}
    groups = defaultdict(list)
    excluded_holdout_rows = 0
    for index, row in enumerate(official_train):
        key = sentence_key(row["sentence"])
        if key in holdout_keys:
            excluded_holdout_rows += 1
        else:
            groups[key].append((index, row["label"]))

    eligible = []
    dropped_conflicts = 0
    dropped_duplicates = 0
    for group in groups.values():
        if len({label for _, label in group}) > 1:
            dropped_conflicts += len(group)
        else:
            eligible.append(group[0])
            dropped_duplicates += len(group) - 1

    indices, labels = zip(*eligible)
    train, dev = train_test_split(
        indices, train_size=train_size, test_size=dev_size,
        stratify=labels, random_state=SPLIT_SEED,
    )
    return train, dev, {
        "excluded_holdout_rows": excluded_holdout_rows,
        "dropped_conflicting_rows": dropped_conflicts,
        "dropped_duplicate_rows": dropped_duplicates,
        "eligible_rows": len(eligible),
    }


def load_splits(tokenizer, train_size, dev_size):
    files = {
        split: hf_hub_download(
            DATASET, filename=f"data/{split}-00000-of-00001.parquet",
            repo_type="dataset", revision=DATASET_REVISION,
        )
        for split in ("train", "validation")
    }
    official = load_dataset("parquet", data_files=files)
    official_train, holdout = official["train"], official["validation"]
    train, dev, audit = select_indices(official_train, holdout["sentence"], train_size, dev_size)

    def tokenize(batch):
        return tokenizer(batch["sentence"], truncation=True, max_length=MAX_LENGTH)

    def prepare(indices):
        return official_train.select(indices).map(
            tokenize, batched=True, remove_columns=["sentence", "idx"],
        ).rename_column("label", "labels")

    return prepare(train), prepare(dev), {
        "dataset": DATASET,
        "revision": DATASET_REVISION,
        "split_seed": SPLIT_SEED,
        "train_idx": official_train.select(train)["idx"],
        "dev_idx": official_train.select(dev)["idx"],
        "audit": audit,
    }
