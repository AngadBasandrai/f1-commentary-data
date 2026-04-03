#!/usr/bin/env python3
"""
Extract person names from article titles across multiple JSON files.
Usage: python extract_names.py <folder_path> [--top N] [--output results.json] [--workers 8]
"""

import json
import argparse
from pathlib import Path
from collections import Counter, defaultdict
from multiprocessing import Pool, cpu_count, Manager


def load_spacy():
    try:
        import spacy
        try:
            nlp = spacy.load("en_core_web_sm")
        except OSError:
            print("Downloading spaCy model (one-time setup)...")
            import subprocess, sys
            subprocess.run([sys.executable, "-m", "spacy", "download", "en_core_web_sm"], check=True)
            nlp = spacy.load("en_core_web_sm")
        return nlp
    except ImportError:
        print("Installing spaCy...")
        import subprocess, sys
        subprocess.run([sys.executable, "-m", "pip", "install", "spacy", "--break-system-packages", "-q"], check=True)
        import spacy
        subprocess.run([sys.executable, "-m", "spacy", "download", "en_core_web_sm"], check=True)
        nlp = spacy.load("en_core_web_sm")
        return nlp


def load_all_articles(folder: Path):
    articles = []
    json_files = sorted(folder.glob("**/*.json"))
    if not json_files:
        raise FileNotFoundError(f"No JSON files found in {folder}")

    print(f"Found {len(json_files)} JSON file(s)")
    for f in json_files:
        with open(f, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, list):
            articles.extend(data)
        elif isinstance(data, dict):
            articles.append(data)
        print(f"  {f.name}: {len(data) if isinstance(data, list) else 1} articles")
    return articles


ENTITY_TYPES = {
    "PERSON": "Person",
    "ORG": "Organization / Team",
    "GPE": "Country / City",
}


def process_chunk(args):
    """
    Runs in a worker process. Loads its own spaCy model and processes
    a slice of articles. Reports progress per article via a shared queue.
    """
    articles_chunk, queue = args
    import spacy
    nlp = spacy.load("en_core_web_sm")

    results = []
    for article in articles_chunk:
        title = article.get("title", "")
        if not title:
            queue.put(1)
            continue

        doc = nlp(title)
        seen_in_title = set()

        for ent in doc.ents:
            if ent.label_ not in ENTITY_TYPES:
                continue
            name = ent.text.strip().title()
            if len(name) > 1 and name not in seen_in_title:
                seen_in_title.add(name)
                results.append((
                    name,
                    ENTITY_TYPES[ent.label_],
                    {
                        "title": title,
                        "date": article.get("date", ""),
                        "outlet": article.get("outlet", ""),
                        "link": article.get("link", "")
                    }
                ))
        queue.put(1)  # signal one article done

    return results


def extract_names_multiprocess(articles: list, num_workers: int = 8):
    from tqdm import tqdm

    chunk_size = max(1, len(articles) // num_workers)
    chunks = [articles[i:i + chunk_size] for i in range(0, len(articles), chunk_size)]

    print(f"Processing {len(articles)} articles across {len(chunks)} workers ({num_workers} cores)...")

    name_count = Counter()
    name_type = {}
    name_articles = defaultdict(list)

    with Manager() as manager:
        queue = manager.Queue()

        # Pass queue into each chunk
        chunk_args = [(chunk, queue) for chunk in chunks]

        with Pool(processes=num_workers) as pool:
            # Submit all work async
            async_result = pool.map_async(process_chunk, chunk_args)

            # Drive the progress bar from the queue on the main process
            with tqdm(total=len(articles), desc="Processing articles", unit="article") as pbar:
                completed = 0
                while completed < len(articles):
                    queue.get()  # blocks until a worker signals one article done
                    pbar.update(1)
                    completed += 1

            # Collect results
            all_chunk_results = async_result.get()

    for chunk_results in all_chunk_results:
        for name, entity_type, article_info in chunk_results:
            name_count[name] += 1
            name_type[name] = entity_type
            name_articles[name].append(article_info)

    return name_count, name_type, name_articles


def print_results(name_count, name_type, name_articles, top_n=None):
    ranked = name_count.most_common(top_n)

    by_type = defaultdict(list)
    for name, count in ranked:
        by_type[name_type.get(name, "Other")].append((name, count))

    print("\n" + "=" * 60)
    print(f"  ENTITIES FOUND IN ARTICLE TITLES ({len(ranked)} unique)")
    print("=" * 60)

    for i, (name, count) in enumerate(ranked, 1):
        kind = name_type.get(name, "")
        print(f"\n{i:>3}. {name} [{kind}] — {count} mention{'s' if count > 1 else ''}")
        for art in name_articles[name]:
            date = art['date'] or 'unknown date'
            outlet = art['outlet'] or ''
            print(f"       [{date}] [{outlet}] {art['title']}")

    print("\n" + "=" * 60)
    print("  SUMMARY BY TYPE")
    for kind, entries in by_type.items():
        print(f"  {kind}: {len(entries)} unique, {sum(c for _, c in entries)} total mentions")
    print(f"\n  Grand total unique: {len(name_count)}")
    print(f"  Grand total mentions: {sum(name_count.values())}")
    print("=" * 60)


def save_results(name_count, name_type, name_articles, output_path: Path):
    results = [
        {
            "name": name,
            "count": count,
        }
        for name, count in name_count.most_common()
    ]
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nResults saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Extract named entities from article title JSONs")
    parser.add_argument("folder", help="Folder containing JSON files")
    parser.add_argument("--top", type=int, default=None, help="Show only top N names")
    parser.add_argument("--output", type=str, default="results.json", help="Save results to this JSON file (default: results.json)")
    parser.add_argument("--workers", type=int, default=8, help="Number of worker processes (default: 8)")
    args = parser.parse_args()

    folder = Path(args.folder)
    if not folder.exists():
        print(f"Error: folder '{folder}' not found.")
        return

    print("Checking NLP model...")
    load_spacy()

    print("Loading articles...")
    articles = load_all_articles(folder)
    print(f"Total articles: {len(articles)}")

    num_workers = min(args.workers, cpu_count(), len(articles))
    name_count, name_type, name_articles = extract_names_multiprocess(articles, num_workers)

    print_results(name_count, name_type, name_articles, top_n=args.top)
    save_results(name_count, name_type, name_articles, Path(args.output))


if __name__ == "__main__":
    main()