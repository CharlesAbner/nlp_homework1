import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


PROJECT_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_DIR / "outputs" / "bert_text_cls"


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def predict(text, model_dir=MODEL_DIR, max_length=64):
    model_dir = Path(model_dir)
    if not model_dir.exists():
        raise FileNotFoundError(f"Model directory not found: {model_dir}. Please run src/train.py first.")

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    device = get_device()
    model.to(device)
    model.eval()

    encoded = tokenizer(
        text,
        truncation=True,
        padding="max_length",
        max_length=max_length,
        return_tensors="pt",
    )
    encoded = {key: value.to(device) for key, value in encoded.items()}

    with torch.no_grad():
        logits = model(**encoded).logits
        probs = torch.softmax(logits, dim=-1).squeeze(0)
        pred_id = int(torch.argmax(probs).item())

    label = model.config.id2label.get(pred_id, str(pred_id))
    mapping_path = model_dir / "label_mapping.json"
    if mapping_path.exists():
        with open(mapping_path, "r", encoding="utf-8") as f:
            id2label = json.load(f)["id2label"]
        label = id2label.get(str(pred_id), label)

    return label, float(probs[pred_id].item())


def parse_args():
    parser = argparse.ArgumentParser(description="Predict a Chinese text label with a fine-tuned BERT model.")
    parser.add_argument("text", help="Chinese text to classify")
    parser.add_argument("--model-dir", default=str(MODEL_DIR))
    parser.add_argument("--max-length", type=int, default=64)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    pred_label, confidence = predict(args.text, args.model_dir, args.max_length)
    print(f"text: {args.text}")
    print(f"label: {pred_label}")
    print(f"confidence: {confidence:.4f}")
