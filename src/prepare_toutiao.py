import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data"


def read_toutiao(raw_file):
    rows = []
    with open(raw_file, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            parts = line.rstrip("\n").split("_!_")
            if len(parts) != 5:
                raise ValueError(f"Bad format at line {line_no}: {line[:80]}")
            news_id, label_id, label_name, title, keywords = parts
            if title:
                rows.append(
                    {
                        "text": title,
                        "label": label_name,
                        "label_id": label_id,
                        "news_id": news_id,
                        "keywords": keywords,
                    }
                )
    return pd.DataFrame(rows)


def stratified_sample(df, samples_per_label, seed):
    if samples_per_label is None:
        return df

    sampled_groups = []
    for _, group in df.groupby("label"):
        sampled_groups.append(group.sample(n=min(len(group), samples_per_label), random_state=seed))

    sampled = pd.concat(sampled_groups, ignore_index=True)
    return sampled.sample(frac=1, random_state=seed).reset_index(drop=True)


def save_splits(df, output_dir, seed):
    train_df, temp_df = train_test_split(
        df,
        test_size=0.3,
        random_state=seed,
        stratify=df["label"],
    )
    valid_df, test_df = train_test_split(
        temp_df,
        test_size=1 / 3,
        random_state=seed,
        stratify=temp_df["label"],
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    columns = ["text", "label"]
    train_df[columns].to_csv(output_dir / "train.csv", index=False)
    valid_df[columns].to_csv(output_dir / "valid.csv", index=False)
    test_df[columns].to_csv(output_dir / "test.csv", index=False)

    label_map = (
        df[["label_id", "label"]]
        .drop_duplicates()
        .sort_values("label_id")
        .reset_index(drop=True)
    )
    label_map.to_csv(output_dir / "label_map.csv", index=False)

    print(f"Saved train: {len(train_df)} rows -> {output_dir / 'train.csv'}")
    print(f"Saved valid: {len(valid_df)} rows -> {output_dir / 'valid.csv'}")
    print(f"Saved test : {len(test_df)} rows -> {output_dir / 'test.csv'}")
    print(f"Saved labels: {len(label_map)} classes -> {output_dir / 'label_map.csv'}")
    print("\nClass distribution:")
    print(df["label"].value_counts().sort_index().to_string())


def parse_args():
    parser = argparse.ArgumentParser(description="Prepare Toutiao news classification data.")
    parser.add_argument("--raw-file", default=str(DATA_DIR / "toutiao_cat_data.txt"))
    parser.add_argument("--output-dir", default=str(DATA_DIR))
    parser.add_argument(
        "--samples-per-label",
        type=int,
        default=1000,
        help="Sample this many rows per class. Use 0 to keep all rows.",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    samples_per_label = args.samples_per_label if args.samples_per_label > 0 else None
    df = read_toutiao(args.raw_file)
    df = stratified_sample(df, samples_per_label, args.seed)
    save_splits(df, Path(args.output_dir), args.seed)


if __name__ == "__main__":
    main()
