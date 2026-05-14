"""
Stratified sampling for DocRED dataset.

Samples approximately documents stratified by:
- Document length (num_sentences)
- Number of entities (num_entities)
- Number of relations (num_triples)

Each dimension is divided into 3 bins using tertiles (33rd and 66th percentiles).
"""

import json
import numpy as np
from collections import defaultdict
from typing import List, Dict, Tuple
import argparse


def load_jsonl(filepath: str) -> List[Dict]:
    """Load JSONL file into list of dictionaries."""
    documents = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            documents.append(json.loads(line.strip()))
    return documents


def save_jsonl(documents: List[Dict], filepath: str):
    """Save list of dictionaries to JSONL file."""
    with open(filepath, 'w', encoding='utf-8') as f:
        for doc in documents:
            f.write(json.dumps(doc, ensure_ascii=False) + '\n')


def compute_tertiles(values: List[float]) -> Tuple[float, float]:
    """Compute 33rd and 66th percentiles (tertiles)."""
    p33 = np.percentile(values, 33.33)
    p66 = np.percentile(values, 66.67)
    return p33, p66


def assign_bin(value: float, low_thresh: float, high_thresh: float) -> str:
    """Assign value to one of three bins: low, medium, high."""
    if value <= low_thresh:
        return "low"
    elif value <= high_thresh:
        return "medium"
    else:
        return "high"


def stratify_documents(documents: List[Dict]) -> Dict[Tuple[str, str, str], List[Dict]]:
    """
    Stratify documents into bins based on three dimensions.
    
    Returns:
        Dictionary mapping (sentences_bin, entities_bin, triples_bin) -> list of documents
    """
    # Extract features
    num_sentences = [doc['num_sentences'] for doc in documents]
    num_entities = [doc['num_entities'] for doc in documents]
    num_triples = [doc['num_triples'] for doc in documents]
    
    # Compute tertiles for each dimension
    sent_p33, sent_p66 = compute_tertiles(num_sentences)
    ent_p33, ent_p66 = compute_tertiles(num_entities)
    trip_p33, trip_p66 = compute_tertiles(num_triples)
    
    print(f"\nTertile boundaries:")
    print(f"  Sentences: low ≤ {sent_p33:.1f}, medium ≤ {sent_p66:.1f}, high > {sent_p66:.1f}")
    print(f"  Entities: low ≤ {ent_p33:.1f}, medium ≤ {ent_p66:.1f}, high > {ent_p66:.1f}")
    print(f"  Triples: low ≤ {trip_p33:.1f}, medium ≤ {trip_p66:.1f}, high > {trip_p66:.1f}")
    
    # Assign each document to a stratum
    strata = defaultdict(list)
    
    for doc in documents:
        sent_bin = assign_bin(doc['num_sentences'], sent_p33, sent_p66)
        ent_bin = assign_bin(doc['num_entities'], ent_p33, ent_p66)
        trip_bin = assign_bin(doc['num_triples'], trip_p33, trip_p66)
        
        stratum_key = (sent_bin, ent_bin, trip_bin)
        strata[stratum_key].append(doc)
    
    return strata


def proportional_stratified_sample(
    strata: Dict[Tuple[str, str, str], List[Dict]],
    target_size: int = 300,
    random_seed: int = 42
) -> List[Dict]:
    """
    Sample documents proportionally from each stratum.
    
    Args:
        strata: Dictionary mapping stratum keys to lists of documents
        target_size: Target number of documents to sample
        random_seed: Random seed for reproducibility
    
    Returns:
        List of sampled documents
    """
    np.random.seed(random_seed)
    
    # Calculate total documents
    total_docs = sum(len(docs) for docs in strata.values())
    
    print(f"\nStratum distribution (total: {total_docs} documents):")
    print(f"{'Sentences':<10} {'Entities':<10} {'Triples':<10} {'Count':<8} {'%':<6} {'Sample':<8}")
    print("-" * 60)
    
    sampled_docs = []
    
    # Sort strata for consistent output
    for stratum_key in sorted(strata.keys()):
        docs = strata[stratum_key]
        stratum_size = len(docs)
        proportion = stratum_size / total_docs
        
        # Calculate sample size for this stratum (proportional allocation)
        sample_size = max(1, int(np.round(target_size * proportion)))
        
        # Don't sample more than available
        sample_size = min(sample_size, stratum_size)
        
        # Sample from this stratum
        sampled = np.random.choice(len(docs), size=sample_size, replace=False)
        stratum_sample = [docs[i] for i in sampled]
        sampled_docs.extend(stratum_sample)
        
        # Print stratum info
        sent_bin, ent_bin, trip_bin = stratum_key
        print(f"{sent_bin:<10} {ent_bin:<10} {trip_bin:<10} "
              f"{stratum_size:<8} {proportion*100:<6.1f} {sample_size:<8}")
    
    print("-" * 60)
    print(f"Total sampled: {len(sampled_docs)} documents")
    
    return sampled_docs

def small_representative_sample(documents, target_size=10, seed=42):
    np.random.seed(seed)

    # Use medians instead of tertiles
    sent_median = np.median([d['num_sentences'] for d in documents])
    ent_median = np.median([d['num_entities'] for d in documents])
    trip_median = np.median([d['num_triples'] for d in documents])

    def bin2(v, m):
        return "low" if v <= m else "high"

    strata = defaultdict(list)

    for doc in documents:
        key = (
            bin2(doc['num_sentences'], sent_median),
            bin2(doc['num_entities'], ent_median),
            bin2(doc['num_triples'], trip_median)
        )
        strata[key].append(doc)

    sampled = []

    # First: take 1 from each non-empty stratum
    for docs in strata.values():
        if docs:
            sampled.append(np.random.choice(docs))

    remaining = target_size - len(sampled)

    if remaining > 0:
        pool = [d for s in strata.values() for d in s if d not in sampled]
        extra = np.random.choice(pool, size=remaining, replace=False)
        sampled.extend(extra)

    return sampled



def print_sample_statistics(documents: List[Dict]):
    """Print statistics about the sampled documents."""
    num_sentences = [doc['num_sentences'] for doc in documents]
    num_entities = [doc['num_entities'] for doc in documents]
    num_triples = [doc['num_triples'] for doc in documents]
    
    print(f"\nSample statistics:")
    print(f"  Sentences: min={min(num_sentences)}, max={max(num_sentences)}, "
          f"mean={np.mean(num_sentences):.1f}, median={np.median(num_sentences):.1f}")
    print(f"  Entities: min={min(num_entities)}, max={max(num_entities)}, "
          f"mean={np.mean(num_entities):.1f}, median={np.median(num_entities):.1f}")
    print(f"  Triples: min={min(num_triples)}, max={max(num_triples)}, "
          f"mean={np.mean(num_triples):.1f}, median={np.median(num_triples):.1f}")
    
    # Count documents with zero triples
    zero_triples = sum(1 for doc in documents if doc['num_triples'] == 0)
    print(f"  Documents with 0 triples: {zero_triples} ({zero_triples/len(documents)*100:.1f}%)")


def main():
    parser = argparse.ArgumentParser(
        description="Stratified sampling for DocRED dataset"
    )
    parser.add_argument(
        'input_file',
        type=str,
        help='Path to input JSONL file'
    )
    parser.add_argument(
        'output_file',
        type=str,
        help='Path to output JSONL file for sampled documents'
    )
    parser.add_argument(
        '--target-size',
        type=int,
        default=300,
        help='Target number of documents to sample (default: 300)'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed for reproducibility (default: 42)'
    )
    parser.add_argument(
        '--stats-only',
        action='store_true',
        help='Only print statistics without sampling'
    )
    
    args = parser.parse_args()
    
    # Load documents
    print(f"Loading documents from {args.input_file}...")
    documents = load_jsonl(args.input_file)
    print(f"Loaded {len(documents)} documents")
    
    if args.stats_only:
        print_sample_statistics(documents)
        return
    
    # For very small benchmarks use small bins
    if args.target_size <= 20:
        print("\nUsing small-benchmark sampling strategy...")
        sampled = small_representative_sample(
            documents,
            target_size=args.target_size,
            seed=args.seed
        )
    else:
            # Stratify documents
        print("\nStratifying documents...")
        strata = stratify_documents(documents)
        # Sample documents
        print(f"\nSampling approximately {args.target_size} documents...")
        sampled = proportional_stratified_sample(
            strata,
            target_size=args.target_size,
            random_seed=args.seed
        )
    
    # Print statistics
    print_sample_statistics(sampled)
    
    # Save sampled documents
    print(f"\nSaving sampled documents to {args.output_file}...")
    save_jsonl(sampled, args.output_file)
    print("Done!")


if __name__ == "__main__":
    main()