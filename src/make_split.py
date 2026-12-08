import argparse
import csv
import hashlib
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

def article_number(article):
    """First 8 hex digits of SHA-256. This is the only source of the split."""
    return int(hashlib.sha256(article.encode("utf-8")).hexdigest()[:8], 16)


def get_split(article):
    """Assign test, validation, or train with no shared articles.

    Test is hash % 5 == 0, about 20% of titles. Validation is hash % 10 == 1.
    It is not hash % 10 == 0: every multiple of 10 is also a multiple of 5,
    so that rule would put the entire validation set inside test.
    """
    number = article_number(article)
    if number % 5 == 0:
        return "test"
    if number % 10 == 1:
        return "validation"
    return "train"


def assert_split_is_disjoint(rows):
    by_split = {}
    for row in rows:
        by_split.setdefault(row["split"], set()).add(row["article"])
    overlap = by_split.get("validation", set()) & by_split.get("test", set())
    if overlap:
        raise SystemExit(f"Validation overlaps test for {len(overlap)} articles.")
    if by_split.get("train", set()) & by_split.get("test", set()):
        raise SystemExit("Train overlaps test.")
    if by_split.get("train", set()) & by_split.get("validation", set()):
        raise SystemExit("Train overlaps validation.")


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
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace an existing split file. The hash rule itself does not change.",
    )
    args = parser.parse_args()

    if args.output.exists() and not args.force:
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
    assert_split_is_disjoint(rows)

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
