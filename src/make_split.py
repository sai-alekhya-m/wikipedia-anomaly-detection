import argparse
import csv
import hashlib
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

def get_split(article):
    hash_value = hashlib.sha256(article.encode("utf-8")).hexdigest()
    number = int(hash_value[:8], 16)

    if number % 5 == 0:
        return "test"
    elif number % 10 == 1:
        return "validation"
    return "train"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--articles",
        type=Path,
        default=ROOT / "data/raw/articles.csv"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "data/processed/article_split.csv"
    )
    args = parser.parse_args()

    if args.output.exists():
        raise SystemExit(
            f"Output already exists: {args.output}\n"
            "Existing splits were not overwritten."
        )

    with args.articles.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if "article" not in (reader.fieldnames or []):
            raise ValueError("Missing 'article' column")
        articles = {
            row["article"].strip()
            for row in reader
            if row["article"].strip()
        }

    rows = [
        {"article": article, "split": get_split(article)}
        for article in sorted(articles)
    ]

    args.output.parent.mkdir(parents=True, exist_ok=True)

    with args.output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["article", "split"])
        writer.writeheader()
        writer.writerows(rows)

    counts = Counter(row["split"] for row in rows)

    print(f"Total articles: {len(rows)}")
    for split in ("train", "validation", "test"):
        print(f"{split}: {counts[split]}")
    print(f"Saved to: {args.output}")


if __name__ == "__main__":
    main()
