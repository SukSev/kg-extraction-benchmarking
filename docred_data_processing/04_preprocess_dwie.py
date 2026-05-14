"""
Preprocess DWIE dataset for KG extraction pipeline.

Converts DWIE format (individual JSON annotation files with downloaded content)
to a clean JSONL dataset matching the pipeline's expected format:
- id: unique document identifier
- text: article content
- entities: entity mentions with types mapped to DocRED's 6-type schema
- gold_triples: ground truth relation triples
- num_entities, num_triples, num_sentences

Usage:
    python 04_preprocess_dwie.py ../data/DWIE-master/data/annos_with_content \
        --output ../data/dwie_processed.jsonl \
        --relation-schema ../schema/dwie_relation_schema.yaml \
        --split train
"""

import json
import argparse
import os
from pathlib import Path
from typing import Dict, List, Optional
import yaml


# Mapping from DWIE's multi-label hierarchical types to DocRED's 6 entity types.
# Priority order: more specific types checked first.
DWIE_TYPE_MAP = {
    # Person types
    "type::person": "PER",
    "type::politician": "PER",
    "type::artist": "PER",
    "type::sport_player": "PER",
    "type::journalist": "PER",
    "type::manager": "PER",
    "type::researcher": "PER",
    "type::writer": "PER",
    "type::musician": "PER",
    "type::filmmaker": "PER",
    "type::actor": "PER",
    "type::teacher": "PER",
    "type::clergy": "PER",
    "type::activist": "PER",
    "type::offender": "PER",
    "type::judge": "PER",
    "type::royalty": "PER",
    "type::military_personnel": "PER",
    "type::sport_coach": "PER",
    "type::sport_head": "PER",
    "type::advisor": "PER",
    "type::employee": "PER",
    "type::business_per": "PER",
    "type::culture_per": "PER",
    "type::education_per": "PER",
    "type::gov_per": "PER",
    "type::health_per": "PER",
    "type::justice_per": "PER",
    "type::police_per": "PER",
    "type::politics_per": "PER",
    "type::science_per": "PER",
    "type::head_of_state": "PER",
    "type::head_of_gov": "PER",
    "type::minister": "PER",
    "type::victim": "PER",
    "type::military_rebel": "PER",
    "type::spokesperson": "PER",
    "type::relative": "PER",
    "type::union_head": "PER",
    "type::union_member": "PER",
    "type::union_rep": "PER",
    "type::mayor_of": "PER",
    "type::education_student": "PER",
    "type::sport_referee": "PER",
    "type::politician_regional": "PER",
    "type::politician_local": "PER",
    "type::politician_national": "PER",
    "type::deity": "PER",
    # Organization types
    "type::organization": "ORG",
    "type::company": "ORG",
    "type::party": "ORG",
    "type::igo": "ORG",
    "type::ngo": "ORG",
    "type::media": "ORG",
    "type::sport_team": "ORG",
    "type::agency": "ORG",
    "type::governmental_organisation": "ORG",
    "type::armed_movement": "ORG",
    "type::so": "ORG",
    "type::education_org": "ORG",
    "type::research_center": "ORG",
    "type::policy_institute": "ORG",
    "type::court": "ORG",
    "type::sport_org": "ORG",
    "type::military_alliance": "ORG",
    "type::ministry": "ORG",
    "type::criminal_org": "ORG",
    "type::music_band": "ORG",
    "type::union": "ORG",
    "type::police": "ORG",
    "type::police_org": "ORG",
    "type::army": "ORG",
    "type::religion_org": "ORG",
    "type::business_org": "ORG",
    "type::politics_org": "ORG",
    "type::culture_org": "ORG",
    "type::health_org": "ORG",
    "type::justice_org": "ORG",
    # Location types
    "type::location": "LOC",
    "type::gpe": "LOC",
    "type::gpe0": "LOC",
    "type::gpe0-x": "LOC",
    "type::gpe1": "LOC",
    "type::gpe1-x": "LOC",
    "type::gpe2": "LOC",
    "type::gpe2-x": "LOC",
    "type::regio": "LOC",
    "type::facility": "LOC",
    "type::waterbody": "LOC",
    "type::island": "LOC",
    "type::mountain": "LOC",
    "type::district": "LOC",
    "type::street": "LOC",
    "type::celestial_loc": "LOC",
    "type::loc": "LOC",
    "type::loc-x": "LOC",
    "type::politics_facility": "LOC",
    "type::business_facility": "LOC",
    "type::sport_facility": "LOC",
    "type::culture_facility": "LOC",
    "type::religion_facility": "LOC",
    "type::health_facility": "LOC",
    "type::military_facility": "LOC",
    "type::education_facility": "LOC",
    "type::prison": "LOC",
    # Time types
    "type::time": "TIME",
    # Numeric/value types
    "type::money": "NUM",
    "type::market_index": "NUM",
    "type::market_exchange": "NUM",
    # Everything else -> MISC
    "type::value": "MISC",
    "type::role": "MISC",
    "type::event": "MISC",
    "type::misc": "MISC",
    "type::other": "MISC",
    "type::language": "MISC",
    "type::ethnicity": "MISC",
    "type::religion": "MISC",
    "type::religion-x": "MISC",
    "type::award": "MISC",
    "type::work_of_art": "MISC",
    "type::film_title": "MISC",
    "type::book_title": "MISC",
    "type::music_title": "MISC",
    "type::tv_title": "MISC",
    "type::culture_title": "MISC",
    "type::exhibition_title": "MISC",
    "type::musical_title": "MISC",
    "type::theatre_title": "MISC",
    "type::war": "MISC",
    "type::treaty": "MISC",
    "type::product": "MISC",
    "type::brand": "MISC",
    "type::technology": "MISC",
    "type::military_equipment": "MISC",
    "type::competition": "MISC",
    "type::sport_competition": "MISC",
    "type::species": "MISC",
    "type::ideology": "MISC",
    "type::movement": "MISC",
    "type::advocacy": "MISC",
    "type::project": "MISC",
    "type::report": "MISC",
    "type::law_of": "MISC",
    "type::holiday": "MISC",
    "type::scandal": "MISC",
    "type::health_disease": "MISC",
    "type::health_drug": "MISC",
    "type::character": "MISC",
    "type::object": "MISC",
    "type::film_award": "MISC",
    "type::sport_award": "MISC",
    "type::book_award": "MISC",
    "type::tv_award": "MISC",
    "type::summit_meeting": "MISC",
    "type::protest": "MISC",
    "type::trade_fair": "MISC",
    "type::festive_event": "MISC",
    "type::religious_event": "MISC",
    "type::politics_event": "MISC",
    "type::military_mission": "MISC",
    "type::incident": "MISC",
    "type::storm": "MISC",
    "type::concept": "MISC",
    "type::case": "MISC",
    "type::festival": "MISC",
    "type::filmfestival": "MISC",
    "type::history": "MISC",
    "type::research_journal": "MISC",
    "type::education_study": "MISC",
    "type::politics_misc": "MISC",
    "type::religion_misc": "MISC",
    "type::culture_misc": "MISC",
    "type::business_misc": "MISC",
    "type::justice_misc": "MISC",
}

# Priority for resolving multi-label types: PER > ORG > LOC > TIME > NUM > MISC
TYPE_PRIORITY = {"PER": 0, "ORG": 1, "LOC": 2, "TIME": 3, "NUM": 4, "MISC": 5}


def resolve_entity_type(tags: List[str]) -> str:
    """Map DWIE multi-label tags to a single DocRED entity type."""
    mapped = set()
    for tag in tags:
        if tag in DWIE_TYPE_MAP:
            mapped.add(DWIE_TYPE_MAP[tag])
    if not mapped:
        return "MISC"
    return min(mapped, key=lambda t: TYPE_PRIORITY[t])


def load_relation_schema(yaml_path: str) -> Dict[str, str]:
    """Load relation schema and return {relation_key: label} mapping."""
    with open(yaml_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return {k: v["label"] for k, v in data["relations"].items()}


def process_document(doc: dict, relation_schema: Dict[str, str]) -> Optional[dict]:
    """Convert a single DWIE document to pipeline format."""
    content = doc.get("content")
    if not content:
        return None

    doc_id = doc["id"]

    # Build concept_id -> entity mapping
    concepts = {c["concept"]: c for c in doc.get("concepts", [])}

    # Skip non-entity concepts (footers, skip markers)
    skip_tags = {"type::footer", "type::skip", "type::none"}

    # Build entities list
    entities = []
    concept_id_to_entity_idx = {}

    # Group mentions by concept
    mentions_by_concept = {}
    for m in doc.get("mentions", []):
        cid = m["concept"]
        if cid not in mentions_by_concept:
            mentions_by_concept[cid] = []
        mentions_by_concept[cid].append(m)

    for concept_id, concept in sorted(concepts.items()):
        tags = set(concept.get("tags", []))
        if tags & skip_tags and not (tags - skip_tags - {"slot::keyword", "topic::none"}):
            continue

        entity_type = resolve_entity_type(concept.get("tags", []))
        entity_name = concept.get("text", "")
        if not entity_name:
            continue

        # Build mention list with character offsets
        mention_list = []
        for m in mentions_by_concept.get(concept_id, []):
            mention_list.append({
                "text": m["text"],
                "begin": m["begin"],
                "end": m["end"],
            })

        entity_idx = len(entities)
        concept_id_to_entity_idx[concept_id] = entity_idx

        entities.append({
            "id": entity_idx,
            "name": entity_name,
            "type": entity_type,
            "mentions": mention_list,
        })

    # Build gold triples
    gold_triples = []
    for rel in doc.get("relations", []):
        s_concept = rel["s"]
        o_concept = rel["o"]
        predicate_key = rel["p"]

        if s_concept not in concept_id_to_entity_idx or o_concept not in concept_id_to_entity_idx:
            continue

        s_idx = concept_id_to_entity_idx[s_concept]
        o_idx = concept_id_to_entity_idx[o_concept]

        predicate_label = relation_schema.get(predicate_key, predicate_key)

        gold_triples.append({
            "subject": entities[s_idx]["name"],
            "predicate": predicate_label,
            "object": entities[o_idx]["name"],
            "relation_id": predicate_key,
            "head_id": s_idx,
            "tail_id": o_idx,
            "evidence_sents": [],
        })

    # Count sentences (rough: split by newlines then periods)
    num_sentences = content.count(". ") + content.count(".\n") + 1

    return {
        "id": doc_id,
        "title": doc_id,
        "text": content,
        "entities": entities,
        "gold_triples": gold_triples,
        "num_entities": len(entities),
        "num_triples": len(gold_triples),
        "num_sentences": num_sentences,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Preprocess DWIE for KG extraction benchmarking"
    )
    parser.add_argument(
        "input_dir",
        help="Path to DWIE annos_with_content directory",
    )
    parser.add_argument(
        "--output",
        default="data/dwie_processed.jsonl",
        help="Path to output JSONL file",
    )
    parser.add_argument(
        "--relation-schema",
        default="schema/dwie_relation_schema.yaml",
        help="Path to DWIE relation schema YAML",
    )
    parser.add_argument(
        "--split",
        choices=["train", "test", "all"],
        default="all",
        help="Which split to include (default: all)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit number of documents to process",
    )
    args = parser.parse_args()

    relation_schema = load_relation_schema(args.relation_schema)

    input_dir = Path(args.input_dir)
    if not input_dir.exists():
        raise FileNotFoundError(
            f"Input directory not found: {input_dir}\n"
            "Have you run download_content.py first?"
        )

    json_files = sorted(input_dir.glob("*.json"))
    if not json_files:
        raise FileNotFoundError(f"No JSON files found in {input_dir}")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    processed = 0
    skipped = 0

    with open(output_path, "w", encoding="utf-8") as out:
        for fpath in json_files:
            with open(fpath, "r", encoding="utf-8") as f:
                doc = json.load(f)

            # Filter by split
            if args.split != "all":
                tags = doc.get("tags", [])
                if args.split not in tags:
                    continue

            result = process_document(doc, relation_schema)
            if result is None:
                skipped += 1
                continue

            json.dump(result, out, ensure_ascii=False)
            out.write("\n")
            processed += 1

            if args.limit and processed >= args.limit:
                break

    print(f"Processed: {processed} documents")
    print(f"Skipped: {skipped} documents (missing content)")
    print(f"Output: {output_path}")


if __name__ == "__main__":
    main()
