"""
Preprocess DocRED dataset for KG extraction pipeline.

Converts DocRED format to a clean JSONL dataset with:
- id: unique document identifier
- text: reconstructed document text
- gold_triples: ground truth triples with schema-aligned predicates
- entities: entity mentions with types and positions
"""

import json
import argparse
from pathlib import Path
from tqdm import tqdm
import yaml


def load_relation_map(yaml_path):
    """
    Load relation schema from YAML and return a mapping:
    { relation_id -> readable label }
    """
    with open(yaml_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    return {
        rid: meta["label"]
        for rid, meta in data["relations"].items()
    }


def reconstruct_text(sents):
    """Reconstruct document text from sentence token lists."""
    return " ".join(" ".join(sent) for sent in sents)


def extract_entity_text(entity_mentions):
    """Use the first mention as the canonical entity name."""
    return entity_mentions[0].get("name", "") if entity_mentions else ""


def process_document(doc, doc_idx, relation_map):
    """
    Process a single DocRED document into benchmark format.
    """
    doc_id = doc.get("title", f"doc_{doc_idx}").replace(" ", "_")

    # Text
    sents = doc.get("sents", [])
    text = reconstruct_text(sents)

    # Entities
    vertex_set = doc.get("vertexSet", [])
    entities = []

    for ent_idx, mentions in enumerate(vertex_set):
        if not mentions:
            continue

        canonical_name = mentions[0].get("name", "")

        types = [m.get("type") for m in mentions if m.get("type")]
        entity_type = max(set(types), key=types.count) if types else "UNKNOWN"

        mention_list = []
        for m in mentions:
            mention_list.append({
                "text": m.get("name", ""),
                "sent_id": m.get("sent_id", -1),
                "pos": m.get("pos", []),
                "type": m.get("type", "")
            })

        entities.append({
            "id": ent_idx,
            "name": canonical_name,
            "type": entity_type,
            "mentions": mention_list
        })

    # Gold triples
    gold_triples = []
    labels = doc.get("labels", [])

    for label in labels:
        h_idx = label.get("h")
        t_idx = label.get("t")
        relation_id = label.get("r")
        evidence = label.get("evidence", [])

        if h_idx < len(vertex_set) and t_idx < len(vertex_set):
            head_name = extract_entity_text(vertex_set[h_idx])
            tail_name = extract_entity_text(vertex_set[t_idx])

            predicate = relation_map.get(relation_id, relation_id)

            gold_triples.append({
                "subject": head_name,
                "predicate": predicate,
                "object": tail_name,
                "relation_id": relation_id,
                "head_id": h_idx,
                "tail_id": t_idx,
                "evidence_sents": evidence
            })

    return {
        "id": doc_id,
        "title": doc.get("title", ""),
        "text": text,
        "entities": entities,
        "gold_triples": gold_triples,
        "num_entities": len(entities),
        "num_triples": len(gold_triples),
        "num_sentences": len(sents)
    }


def preprocess_docred(input_path, output_path, relation_map):
    """
    Preprocess the full DocRED dataset into JSONL.
    """
    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError("Expected DocRED data to be a list")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as out:
        for idx, doc in enumerate(tqdm(data, desc="Processing documents")):
            processed = process_document(doc, idx, relation_map)
            json.dump(processed, out, ensure_ascii=False)
            out.write("\n")


def main():
    parser = argparse.ArgumentParser(
        description="Preprocess DocRED for KG extraction benchmarking"
    )
    parser.add_argument(
        "input",
        help="Path to DocRED JSON file"
    )
    parser.add_argument(
        "output",
        help="Path to output JSONL file"
    )
    parser.add_argument(
        "--schema",
        default="data/docred_relation_schema.yaml",
        help="Path to relation schema YAML"
    )

    args = parser.parse_args()

    relation_map = load_relation_map(args.schema)
    preprocess_docred(args.input, args.output, relation_map)


if __name__ == "__main__":
    main()
