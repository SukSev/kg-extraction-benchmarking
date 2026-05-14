"""
Build a prompt-optimized relation ontology for DocRED.

- Extracts relation IDs from DocRED
- Fetches label + description from Wikidata
- Uses optional JSON cache
- Outputs a clean YAML schema for prompt injection
"""

import json
import time
from pathlib import Path
from collections import Counter

import requests
from tqdm import tqdm
import yaml


WIKIDATA_API = "https://www.wikidata.org/w/api.php"


def extract_relation_ids(docred_path):
    """
    Extract all unique relation IDs appearing in DocRED.
    """
    with open(docred_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    relation_ids = Counter()

    for doc in data:
        for label in doc.get("labels", []):
            rel_id = label.get("r")
            if rel_id:
                relation_ids[rel_id] += 1

    return list(relation_ids.keys())


def fetch_wikidata_relations(property_ids, batch_size=50, delay=0.1):
    """
    Fetch English labels and descriptions for Wikidata property IDs.
    """
    headers = {
        "User-Agent": "DocRED-RelationMapper/1.0 (markus.ilves@ut.ee)"
    }

    relations = {}

    for i in tqdm(range(0, len(property_ids), batch_size), desc="Fetching Wikidata"):
        batch = property_ids[i:i + batch_size]
        ids_str = "|".join(batch)

        params = {
            "action": "wbgetentities",
            "ids": ids_str,
            "props": "labels|descriptions",
            "languages": "en",
            "format": "json"
        }

        response = requests.get(
            WIKIDATA_API,
            params=params,
            headers=headers,
            timeout=10
        )
        response.raise_for_status()
        data = response.json()

        for pid, entity in data.get("entities", {}).items():
            label = entity.get("labels", {}).get("en", {}).get("value", pid)
            description = entity.get("descriptions", {}).get("en", {}).get("value", "")

            relations[pid] = {
                "label": label,
                "description": description
            }

        time.sleep(delay)

    return relations


def load_cache(cache_path):
    """
    Load cached Wikidata relation metadata if present.
    """
    if not cache_path.exists():
        return {}

    with open(cache_path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_cache(cache_path, cache):
    """
    Persist Wikidata relation metadata cache.
    """
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(cache, f, indent=2, ensure_ascii=False)


def write_prompt_yaml(relation_map, output_path):
    """
    Write prompt-ready relation ontology YAML.
    """
    schema = {
        "relations": relation_map
    }

    with open(output_path, "w", encoding="utf-8") as f:
        yaml.dump(
            schema,
            f,
            allow_unicode=True,
            sort_keys=True,
            default_flow_style=False
        )


def main():
    docred_path = Path("data/train_annotated.json")
    output_yaml = Path("data/docred_relation_schema.yaml")
    cache_path = Path("data/wikidata_relation_cache.json")

    relation_ids = extract_relation_ids(docred_path)

    cache = load_cache(cache_path)
    missing = [rid for rid in relation_ids if rid not in cache]

    if missing:
        fetched = fetch_wikidata_relations(missing)
        cache.update(fetched)
        save_cache(cache_path, cache)

    # Keep only relations observed in DocRED
    relation_map = {
        rid: cache[rid]
        for rid in relation_ids
        if rid in cache
    }

    write_prompt_yaml(relation_map, output_yaml)

    print(f"Prompt ontology written to: {output_yaml}")
    print(f"Wikidata cache updated at: {cache_path}")


if __name__ == "__main__":
    main()
