import argparse
import json
import random
from pathlib import Path

import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer


PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data"
OUTPUT_DIR = PROJECT_DIR / "outputs" / "bert_text_cls"


class TextClassificationDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length):
        self.texts = list(texts)
        self.labels = list(labels)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, index):
        encoded = self.tokenizer(
            self.texts[index],
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )
        item = {key: value.squeeze(0) for key, value in encoded.items()}
        item["labels"] = torch.tensor(self.labels[index], dtype=torch.long)
        return item


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_data(train_path, valid_path=None):
    train_df = pd.read_csv(train_path)
    if "text" not in train_df.columns or "label" not in train_df.columns:
        raise ValueError("CSV must contain two columns: text,label")

    if valid_path and Path(valid_path).exists():
        valid_df = pd.read_csv(valid_path)
    else:
        stratify = train_df["label"] if train_df["label"].value_counts().min() >= 2 else None
        train_df, valid_df = train_test_split(
            train_df,
            test_size=0.25,
            random_state=42,
            stratify=stratify,
        )
    return train_df.reset_index(drop=True), valid_df.reset_index(drop=True)


def encode_labels(train_df, valid_df):
    labels = sorted(set(train_df["label"].tolist()) | set(valid_df["label"].tolist()))
    label2id = {str(label): index for index, label in enumerate(labels)}
    id2label = {str(index): str(label) for label, index in label2id.items()}

    train_df = train_df.copy()
    valid_df = valid_df.copy()
    train_df["label_id"] = train_df["label"].astype(str).map(label2id)
    valid_df["label_id"] = valid_df["label"].astype(str).map(label2id)
    return train_df, valid_df, label2id, id2label


def evaluate(model, data_loader, device):
    model.eval()
    all_preds = []
    all_labels = []
    total_loss = 0.0

    with torch.no_grad():
        for batch in data_loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            outputs = model(**batch)
            total_loss += outputs.loss.item()
            preds = outputs.logits.argmax(dim=-1)
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(batch["labels"].cpu().tolist())

    accuracy = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    return total_loss / max(len(data_loader), 1), accuracy, f1


def train(args):
    set_seed(args.seed)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    train_df, valid_df = load_data(args.train_file, args.valid_file)
    train_df, valid_df, label2id, id2label = encode_labels(train_df, valid_df)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=len(label2id),
        id2label={int(key): value for key, value in id2label.items()},
        label2id=label2id,
    )

    train_dataset = TextClassificationDataset(
        train_df["text"], train_df["label_id"], tokenizer, args.max_length
    )
    valid_dataset = TextClassificationDataset(
        valid_df["text"], valid_df["label_id"], tokenizer, args.max_length
    )
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    valid_loader = DataLoader(valid_dataset, batch_size=args.batch_size)

    device = get_device()
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)

    print(f"Device: {device}")
    print(f"Train samples: {len(train_dataset)}, valid samples: {len(valid_dataset)}")
    print(f"Labels: {label2id}")

    best_f1 = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        progress = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}")

        for batch in progress:
            batch = {key: value.to(device) for key, value in batch.items()}
            optimizer.zero_grad()
            outputs = model(**batch)
            loss = outputs.loss
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            progress.set_postfix(loss=f"{loss.item():.4f}")

        train_loss = total_loss / max(len(train_loader), 1)
        valid_loss, valid_acc, valid_f1 = evaluate(model, valid_loader, device)
        print(
            f"Epoch {epoch}: train_loss={train_loss:.4f}, "
            f"valid_loss={valid_loss:.4f}, valid_acc={valid_acc:.4f}, valid_f1={valid_f1:.4f}"
        )

        if valid_f1 > best_f1:
            best_f1 = valid_f1
            model.save_pretrained(OUTPUT_DIR)
            tokenizer.save_pretrained(OUTPUT_DIR)
            with open(OUTPUT_DIR / "label_mapping.json", "w", encoding="utf-8") as f:
                json.dump({"label2id": label2id, "id2label": id2label}, f, ensure_ascii=False, indent=2)
            print(f"Saved best model to {OUTPUT_DIR}")


def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune BERT for Chinese text classification.")
    parser.add_argument("--train-file", default=str(DATA_DIR / "train.csv"))
    parser.add_argument("--valid-file", default=str(DATA_DIR / "valid.csv"))
    parser.add_argument("--model-name", default="bert-base-chinese")
    parser.add_argument("--max-length", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
