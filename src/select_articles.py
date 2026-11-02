
import csv
import os
import random
import time
from collections import deque
from pathlib import Path

import requests

API_URL = "https://en.wikipedia.org/w/api.php"

CATEGORIES = {
    "politics": "Category:Politics",
    "sports": "Category:Sports",
    "science": "Category:Science",
    "disasters": "Category:Disasters",
}

ARTICLES_PER_CATEGORY = 500
CANDIDATE_POOL_SIZE = 1500
MAX_CATEGORIES_TO_VISIT = 250
MAX_DEPTH = 4
SEED = 42

OUTPUT_FILE = (
    Path(__file__).resolve().parent.parent
    / "data" / "raw" / "articles.csv"
)


def get_category_members(session, category_title):
    """Fetch article pages and subcategories from Wikipedia."""

    params = {
        "action": "query",
        "list": "categorymembers",
        "cmtitle": category_title,
        "cmtype": "page|subcat",
        "cmlimit": 500,
        "format": "json",
        "formatversion": 2,
    }

    while True:
        
        for attempt in range(5):
            response = session.get(
                API_URL, params=params, timeout=30
            )

            if response.status_code in (429, 503):
                retry_after = response.headers.get(
                    "Retry-After"
                )

                try:
                    wait_time = max(7, int(retry_after))
                except (TypeError, ValueError):
                    wait_time = 30 * (attempt + 1)

                print(
                    f"Rate limited. Waiting "
                    f"{wait_time} seconds..."
                )

                time.sleep(wait_time)
                continue

            response.raise_for_status()
            break
        else:
            raise RuntimeError(
                "API requests repeatedly rate limited. "
                "Stop and try again later."
            )

        # Slow down successful requests as well
        time.sleep(7)

        data = response.json()

        if "error" in data:
            raise RuntimeError(data["error"])

        yield from data.get("query", {}).get(
            "categorymembers", []
        )

        continuation = data.get("continue")

        if not continuation:
            break

        params.update(continuation)
        time.sleep(0.2)


def collect_candidates(session, root_category, used_ids, rng):
    """To explore categories to discover article candidates."""

    queue = deque([(root_category, 0)])
    visited = set()
    candidates = {}

    while (
        queue
        and len(candidates) < CANDIDATE_POOL_SIZE
        and len(visited) < MAX_CATEGORIES_TO_VISIT
    ):
        category, depth = queue.popleft()

        if category in visited:
            continue

        visited.add(category)
        subcategories = []

        for member in get_category_members(
            session, category
        ):
            namespace = member["ns"]

            if namespace == 0:
                page_id = member["pageid"]

                if page_id not in used_ids:
                    candidates[page_id] = {
                        "article": member["title"],
                        "source_category": category,
                        "page_id": page_id,
                    }

            elif namespace == 14 and depth < MAX_DEPTH:
                subcategories.append(member["title"])

        rng.shuffle(subcategories)

        for subcategory in subcategories:
            if subcategory not in visited:
                queue.append((subcategory, depth + 1))

        print(
            f"Scanned {category}: "
            f"{len(candidates)} candidate articles"
        )

    return list(candidates.values())


def main():
    user_agent = os.environ.get("WIKIMEDIA_USER_AGENT")

    if not user_agent:
        raise RuntimeError(
            "Set WIKIMEDIA_USER_AGENT with your "
            "project name and contact email."
        )

    rng = random.Random(SEED)
    selected_ids = set()
    selected_articles = []

    with requests.Session() as session:
        session.headers.update({
            "User-Agent": user_agent
        })

        for label, root_category in CATEGORIES.items():
            print(f"\nCollecting {label} articles...")

            candidates = collect_candidates(
                session, root_category, selected_ids, rng
            )

            if len(candidates) < ARTICLES_PER_CATEGORY:
                raise RuntimeError(
                    f"Only {len(candidates)} candidates "
                    f"found for {label}. Review the "
                    "category roots or search limits."
                )

            chosen = rng.sample(
                candidates, ARTICLES_PER_CATEGORY
            )

            for article in chosen:
                selected_ids.add(article["page_id"])

                selected_articles.append({
                    "article": article["article"],
                    "category": label,
                    "source_category": article[
                        "source_category"
                    ],
                    "page_id": article["page_id"],
                })

            print(f"Selected {len(chosen)} {label} articles")

    OUTPUT_FILE.parent.mkdir(
        parents=True, exist_ok=True
    )

    with OUTPUT_FILE.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "article",
                "category",
                "source_category",
                "page_id",
            ],
        )

        writer.writeheader()
        writer.writerows(selected_articles)

    print(f"\nTotal articles: {len(selected_articles)}")
    print(f"Saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
