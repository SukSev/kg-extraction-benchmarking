"""
Knowledge Graph Extraction Evaluation Script

Evaluates LLM-based knowledge graph extraction against gold annotations.
Supports multiple models, runs, and configurations for comparative analysis.

"""

import json
import argparse
import sys
from pathlib import Path
from typing import Dict, List, Tuple, Set, Optional, Any
from dataclasses import dataclass, asdict
from collections import defaultdict
import re
import textwrap
import statistics

import numpy as np
from scipy.optimize import linear_sum_assignment

# Allow `python evaluation/kg_evaluator.py` to find the shared `src.utils.text`
# helper regardless of the caller's CWD.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
from src.utils.text import normalize_name as _normalize_name


@dataclass
class EntityMatch:
    """Represents a matched entity between prediction and gold."""
    pred_entity: Dict[str, Any]
    gold_entity: Dict[str, Any]
    match_type: str  # 'exact', 'partial', 'alias'
    

@dataclass
class TripleMatch:
    """Represents a matched triple between prediction and gold."""
    pred_triple: Dict[str, Any]
    gold_triple: Dict[str, Any]
    match_type: str  # 'exact', 'entity_mismatch', 'relation_mismatch'


@dataclass
class EntityMetrics:
    """Entity-level evaluation metrics."""
    precision: float
    recall: float
    f1: float
    true_positives: int
    false_positives: int
    false_negatives: int
    total_predicted: int
    total_gold: int


@dataclass
class TripleMetrics:
    """Triple-level evaluation metrics."""
    precision: float
    recall: float
    f1: float
    true_positives: int
    false_positives: int
    false_negatives: int
    total_predicted: int
    total_gold: int
    
    # Additional breakdowns
    exact_matches: int
    entity_errors: int
    relation_errors: int


@dataclass
class ErrorAnalysis:
    """Detailed error analysis."""
    hallucinated_entities: List[Dict[str, Any]]
    missed_entities: List[Dict[str, Any]]
    hallucinated_triples: List[Dict[str, Any]]
    missed_triples: List[Dict[str, Any]]
    schema_violations: List[Dict[str, Any]]
    relation_label_mismatches: List[Dict[str, Any]]
    entity_boundary_errors: List[Dict[str, Any]]


@dataclass
class DocumentResult:
    """Results for a single document."""
    doc_id: str
    model: str
    iteration: int
    entity_metrics: EntityMetrics
    triple_metrics: TripleMetrics
    error_analysis: ErrorAnalysis
    metadata: Dict[str, Any]
    matched_triples: List[Tuple[Dict[str, Any], Dict[str, Any]]] = None  # (pred, gold) pairs
    
    def __post_init__(self):
        if self.matched_triples is None:
            self.matched_triples = []


class ValidationError(Exception):
    """Raised when input data validation fails."""
    pass


class KGEvaluator:
    """Main evaluator class for knowledge graph extraction."""
    
    def __init__(self,
                 allow_partial_entity_match: bool = False):
        """
        Initialize evaluator.

        Args:
            allow_partial_entity_match: If True, substring containment counts as a
                match for the purposes of populating ``entity_boundary_errors``.
                Partial matches are reported as boundary errors only and never
                count as true positives — the corresponding predicted entity is
                still a false positive and the gold entity is still a false
                negative. Defaults to False to match the strict matching
                described in the methodology.
        """
        self.allow_partial_entity_match = allow_partial_entity_match
        
    def normalize_string(self, s: str) -> str:
        """
        Normalize string for comparison.

        Delegates to the project-wide ``normalize_name`` helper so that
        extraction-time, cache-time, and evaluation-time normalisation
        are guaranteed identical.
        """
        return _normalize_name(s)
    
    def normalize_entity_name(self, name: str) -> str:
        """
        Normalize entity name for matching.
        
        Removes common punctuation variations.
        """
        normalized = self.normalize_string(name)
        # Remove common punctuation variations
        normalized = normalized.replace('(', '').replace(')', '')
        normalized = normalized.replace(',', '')
        return normalized
    
    def validate_entity(self, entity: Dict[str, Any], entity_type: str = "entity") -> None:
        """
        Validate entity structure.
        
        Args:
            entity: Entity dictionary to validate
            entity_type: Type label for error messages
            
        Raises:
            ValidationError: If entity structure is invalid
        """
        if not isinstance(entity, dict):
            raise ValidationError(f"{entity_type} must be a dictionary, got {type(entity)}")
        
        if 'name' not in entity:
            raise ValidationError(f"{entity_type} missing required field 'name': {entity}")
        
        if not isinstance(entity['name'], str):
            raise ValidationError(f"{entity_type} 'name' must be a string, got {type(entity['name'])}")
    
    def validate_triple(self, triple: Dict[str, Any], triple_type: str = "triple") -> None:
        """
        Validate triple structure.
        
        Args:
            triple: Triple dictionary to validate
            triple_type: Type label for error messages
            
        Raises:
            ValidationError: If triple structure is invalid
        """
        if not isinstance(triple, dict):
            raise ValidationError(f"{triple_type} must be a dictionary, got {type(triple)}")
        
        required_fields = ['subject', 'predicate', 'object']
        for field in required_fields:
            if field not in triple:
                raise ValidationError(f"{triple_type} missing required field '{field}': {triple}")
            if not isinstance(triple[field], str):
                raise ValidationError(f"{triple_type} '{field}' must be a string, got {type(triple[field])}")
    
    def detect_duplicates(self, entities: List[Dict[str, Any]]) -> List[Tuple[int, int]]:
        """
        Detect duplicate entities.
        
        Returns:
            List of (index1, index2) pairs of duplicate entities
        """
        duplicates = []
        normalized_names = {}
        
        for i, entity in enumerate(entities):
            name = self.normalize_entity_name(entity.get('name', ''))
            if name in normalized_names:
                duplicates.append((normalized_names[name], i))
            else:
                normalized_names[name] = i
        
        return duplicates
    
    def entities_match(self, pred_entity: Dict[str, Any], gold_entity: Dict[str, Any]) -> Tuple[bool, str]:
        """
        Check if predicted entity matches gold entity.
        
        Matching is done in order of preference:
        1. Exact name match
        2. Alias match (any predicted name/alias matches any gold name/alias)
        3. Partial match (substring containment, if enabled)
        
        Args:
            pred_entity: Predicted entity
            gold_entity: Gold standard entity
            
        Returns:
            (match, match_type) where match_type is 'exact', 'partial', 'alias', or 'none'
        """
        pred_name = self.normalize_entity_name(pred_entity.get('name', ''))
        gold_name = self.normalize_entity_name(gold_entity.get('name', ''))
        
        # Exact match
        if pred_name == gold_name:
            return True, 'exact'
        
        # Check aliases
        pred_aliases = [self.normalize_entity_name(a) for a in pred_entity.get('alias', [])]
        gold_aliases = [self.normalize_entity_name(a) for a in gold_entity.get('alias', [])]
        
        all_pred_names = [pred_name] + pred_aliases
        all_gold_names = [gold_name] + gold_aliases
        
        for pn in all_pred_names:
            for gn in all_gold_names:
                if pn == gn:
                    return True, 'alias'
        
        # Partial match (substring)
        if self.allow_partial_entity_match:
            for pn in all_pred_names:
                for gn in all_gold_names:
                    if pn and gn and (pn in gn or gn in pn):
                        return True, 'partial'
        
        return False, 'none'
    
    def find_matching_gold_entity(self, pred_entity: Dict[str, Any], 
                                  gold_entities: List[Dict[str, Any]]) -> Optional[Tuple[Dict[str, Any], str]]:
        """
        Find matching gold entity for a predicted entity.
        
        Args:
            pred_entity: Predicted entity
            gold_entities: List of gold entities
            
        Returns:
            (gold_entity, match_type) or None if no match
        """
        for gold_entity in gold_entities:
            match, match_type = self.entities_match(pred_entity, gold_entity)
            if match:
                return gold_entity, match_type
        return None
    
    def build_entity_name_mapping(self, pred_entities: List[Dict[str, Any]],
                                 gold_entities: List[Dict[str, Any]],
                                 pred_to_gold_idx: Dict[int, int]) -> Dict[str, str]:
        """
        Build comprehensive entity name mapping including all aliases.

        Uses the actual pred→gold pairing produced by entity matching so that
        the mapping cannot disagree with what was scored as a true positive.

        Args:
            pred_entities: List of predicted entities
            gold_entities: List of gold entities
            pred_to_gold_idx: Mapping from matched predicted entity index to its
                paired gold entity index

        Returns:
            Dictionary mapping normalized predicted names to normalized gold names
        """
        entity_name_mapping = {}

        for pred_idx, gold_idx in pred_to_gold_idx.items():
            pred_entity = pred_entities[pred_idx]
            gold_entity = gold_entities[gold_idx]

            pred_name = self.normalize_entity_name(pred_entity.get('name', ''))
            pred_aliases = [self.normalize_entity_name(a) for a in pred_entity.get('alias', [])]
            all_pred_names = [pred_name] + pred_aliases

            gold_name = self.normalize_entity_name(gold_entity.get('name', ''))

            for pn in all_pred_names:
                if pn:
                    entity_name_mapping[pn] = gold_name

        return entity_name_mapping
    
    def compute_triple_match_score(self, pred_triple: Dict[str, Any], 
                                   gold_triple: Dict[str, Any], 
                                   entity_matches: Dict[str, str]) -> Tuple[float, str]:
        """
        Compute match score between predicted and gold triple.
        
        Returns a score from 0 to 1 and a match type description.
        Higher scores indicate better matches.
        
        Args:
            pred_triple: Predicted triple
            gold_triple: Gold triple
            entity_matches: Mapping from predicted entity names to gold entity names
            
        Returns:
            (score, match_type) where score is 0.0-1.0 and match_type describes the match
        """
        # Normalize names
        pred_subj = self.normalize_entity_name(pred_triple.get('subject', ''))
        pred_obj = self.normalize_entity_name(pred_triple.get('object', ''))
        gold_subj = self.normalize_entity_name(gold_triple.get('subject', ''))
        gold_obj = self.normalize_entity_name(gold_triple.get('object', ''))
        
        # Map predicted entities to gold if possible
        pred_subj_mapped = entity_matches.get(pred_subj, pred_subj)
        pred_obj_mapped = entity_matches.get(pred_obj, pred_obj)
        
        # Check if entities match
        entities_match = (pred_subj_mapped == gold_subj and pred_obj_mapped == gold_obj)
        
        # Check if relation matches
        pred_rel = self.normalize_string(pred_triple.get('predicate', ''))
        gold_rel = self.normalize_string(gold_triple.get('predicate', ''))
        
        # Also check relation_id if available (also case insensitive now)
        pred_rel_id = self.normalize_string(pred_triple.get('relation_id', ''))
        gold_rel_id = self.normalize_string(gold_triple.get('relation_id', ''))
        
        relation_matches = False
        if pred_rel_id and gold_rel_id and pred_rel_id == gold_rel_id:
            relation_matches = True
        elif pred_rel == gold_rel:
            relation_matches = True
        
        # Compute score and match type
        if entities_match and relation_matches:
            return 1.0, 'exact'
        elif entities_match and not relation_matches:
            return 0.5, 'relation_mismatch'
        elif not entities_match and relation_matches:
            return 0.3, 'entity_mismatch'
        else:
            return 0.0, 'no_match'
    
    def hungarian_matching(self, pred_triples: List[Dict[str, Any]], 
                          gold_triples: List[Dict[str, Any]],
                          entity_name_mapping: Dict[str, str]) -> List[Tuple[int, int, float, str]]:
        """
        Perform optimal bipartite matching between predicted and gold triples
        using the Hungarian algorithm (Kuhn-Munkres).
        
        Args:
            pred_triples: List of predicted triples
            gold_triples: List of gold triples
            entity_name_mapping: Mapping from predicted entity names to gold names
            
        Returns:
            List of (pred_idx, gold_idx, score, match_type) tuples for matched pairs
        """
        if not pred_triples or not gold_triples:
            return []

        # Build cost matrix (we want to maximize score, so use negative costs)
        n_pred = len(pred_triples)
        n_gold = len(gold_triples)

        # Store scores and match types
        scores = {}
        match_types = {}

        cost_matrix = np.zeros((n_pred, n_gold))

        for i, pred_triple in enumerate(pred_triples):
            for j, gold_triple in enumerate(gold_triples):
                score, match_type = self.compute_triple_match_score(
                    pred_triple, gold_triple, entity_name_mapping
                )
                scores[(i, j)] = score
                match_types[(i, j)] = match_type
                # Use negative for cost (we want to maximize score)
                cost_matrix[i, j] = -score

        # Hungarian algorithm for optimal bipartite matching.
        row_ind, col_ind = linear_sum_assignment(cost_matrix)

        matches = []
        for pred_idx, gold_idx in zip(row_ind, col_ind):
            score = scores[(pred_idx, gold_idx)]
            match_type = match_types[(pred_idx, gold_idx)]
            # Only include matches with score > 0
            if score > 0:
                matches.append((pred_idx, gold_idx, score, match_type))

        return matches
    
    def evaluate_entities(self, pred_entities: List[Dict[str, Any]],
                         gold_entities: List[Dict[str, Any]]) -> Tuple[EntityMetrics, Set[int], Set[int], ErrorAnalysis, Dict[int, int]]:
        """
        Evaluate entity extraction.

        Args:
            pred_entities: List of predicted entities
            gold_entities: List of gold entities

        Returns:
            (metrics, matched_pred_indices, matched_gold_indices, error_analysis, pred_to_gold_idx)
        """
        # Validate entities
        for i, entity in enumerate(pred_entities):
            try:
                self.validate_entity(entity, f"Predicted entity {i}")
            except ValidationError as e:
                print(f"Warning: {e}")

        for i, entity in enumerate(gold_entities):
            try:
                self.validate_entity(entity, f"Gold entity {i}")
            except ValidationError as e:
                print(f"Warning: {e}")

        # Detect duplicates
        pred_dups = self.detect_duplicates(pred_entities)
        if pred_dups:
            print(f"Warning: Found {len(pred_dups)} duplicate predicted entities")

        gold_dups = self.detect_duplicates(gold_entities)
        if gold_dups:
            print(f"Warning: Found {len(gold_dups)} duplicate gold entities")

        # Handle empty case: if both are empty, this is perfect (F1 = 1.0)
        if not pred_entities and not gold_entities:
            metrics = EntityMetrics(
                precision=1.0,
                recall=1.0,
                f1=1.0,
                true_positives=0,
                false_positives=0,
                false_negatives=0,
                total_predicted=0,
                total_gold=0
            )
            error_analysis = ErrorAnalysis(
                hallucinated_entities=[],
                missed_entities=[],
                hallucinated_triples=[],
                missed_triples=[],
                schema_violations=[],
                relation_label_mismatches=[],
                entity_boundary_errors=[]
            )
            return metrics, set(), set(), error_analysis, {}

        matched_pred: Set[int] = set()
        matched_gold: Set[int] = set()
        pred_to_gold_idx: Dict[int, int] = {}

        hallucinated = []
        entity_boundary_errors = []

        n_pred = len(pred_entities)
        n_gold = len(gold_entities)

        # Optimal one-to-one matching via Hungarian algorithm.
        # Scores: exact=1.0, alias=0.9, partial=0.1 (only when partial matching
        # is enabled). The 0.9/0.1 spread guarantees Hungarian prefers exact
        # over alias and never picks a partial in place of a real match.
        # Only exact and alias count as true positives; partial matches are
        # recorded as boundary errors and the predicted entity is still a
        # false positive (its gold counterpart still a false negative).
        if n_pred and n_gold:
            score_matrix = np.zeros((n_pred, n_gold))
            type_matrix = [['none'] * n_gold for _ in range(n_pred)]
            for i, pe in enumerate(pred_entities):
                for j, ge in enumerate(gold_entities):
                    ok, mt = self.entities_match(pe, ge)
                    if not ok:
                        continue
                    if mt == 'exact':
                        score_matrix[i, j] = 1.0
                    elif mt == 'alias':
                        score_matrix[i, j] = 0.9
                    elif mt == 'partial':
                        score_matrix[i, j] = 0.1
                    type_matrix[i][j] = mt

            row_ind, col_ind = linear_sum_assignment(-score_matrix)

            assigned_pred: Set[int] = set()
            for i, j in zip(row_ind, col_ind):
                if score_matrix[i, j] <= 0:
                    continue
                mt = type_matrix[i][j]
                if mt == 'partial':
                    entity_boundary_errors.append({
                        'predicted': pred_entities[i],
                        'gold': gold_entities[j],
                        'issue': 'boundary_mismatch'
                    })
                    hallucinated.append(pred_entities[i])
                else:
                    matched_pred.add(int(i))
                    matched_gold.add(int(j))
                    pred_to_gold_idx[int(i)] = int(j)
                assigned_pred.add(int(i))

            for i in range(n_pred):
                if i not in assigned_pred:
                    hallucinated.append(pred_entities[i])
        else:
            # No gold entities: every prediction is hallucinated.
            # No predictions: nothing to assign; missed handled below.
            for pe in pred_entities:
                hallucinated.append(pe)

        # Find missed entities
        missed = [gold_entities[i] for i in range(n_gold) if i not in matched_gold]

        # Bipartite matching guarantees |matched_pred| == |matched_gold|, so
        # tp is symmetric and precision/recall/f1 are bounded by [0, 1].
        tp = len(matched_pred)
        fp = n_pred - tp
        fn = n_gold - tp

        precision = tp / n_pred if n_pred else 0.0
        recall = tp / n_gold if n_gold else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        
        metrics = EntityMetrics(
            precision=precision,
            recall=recall,
            f1=f1,
            true_positives=tp,
            false_positives=fp,
            false_negatives=fn,
            total_predicted=len(pred_entities),
            total_gold=len(gold_entities)
        )
        
        error_analysis = ErrorAnalysis(
            hallucinated_entities=hallucinated,
            missed_entities=missed,
            hallucinated_triples=[],
            missed_triples=[],
            schema_violations=[],
            relation_label_mismatches=[],
            entity_boundary_errors=entity_boundary_errors
        )
        
        return metrics, matched_pred, matched_gold, error_analysis, pred_to_gold_idx

    def evaluate_triples(self, pred_triples: List[Dict[str, Any]],
                        gold_triples: List[Dict[str, Any]],
                        entity_name_mapping: Dict[str, str],
                        schema: Optional[Dict[str, Any]] = None) -> Tuple[TripleMetrics, ErrorAnalysis, List[Tuple[Dict[str, Any], Dict[str, Any]]]]:
        """
        Evaluate relation/triple extraction using optimal matching.
        
        Args:
            pred_triples: List of predicted triples
            gold_triples: List of gold triples
            entity_name_mapping: Mapping from predicted entity names to gold names
            schema: Optional schema for validation
            
        Returns:
            (metrics, error_analysis, matched_triples)
        """
        # Validate triples
        for i, triple in enumerate(pred_triples):
            try:
                self.validate_triple(triple, f"Predicted triple {i}")
            except ValidationError as e:
                print(f"Warning: {e}")
        
        for i, triple in enumerate(gold_triples):
            try:
                self.validate_triple(triple, f"Gold triple {i}")
            except ValidationError as e:
                print(f"Warning: {e}")
        
        # Handle empty case: if both are empty, this is perfect (F1 = 1.0)
        if not pred_triples and not gold_triples:
            metrics = TripleMetrics(
                precision=1.0,
                recall=1.0,
                f1=1.0,
                true_positives=0,
                false_positives=0,
                false_negatives=0,
                total_predicted=0,
                total_gold=0,
                exact_matches=0,
                entity_errors=0,
                relation_errors=0
            )
            error_analysis = ErrorAnalysis(
                hallucinated_entities=[],
                missed_entities=[],
                hallucinated_triples=[],
                missed_triples=[],
                schema_violations=[],
                relation_label_mismatches=[],
                entity_boundary_errors=[]
            )
            return metrics, error_analysis, []
        
        matched_pairs = []
        exact_matches = 0
        entity_errors = 0
        relation_errors = 0
        
        relation_mismatches = []
        schema_violations = []
        
        # Check for schema violations in predictions
        if schema and 'relations' in schema:
            for pred_triple in pred_triples:
                pred_rel_id = self.normalize_string(pred_triple.get('relation_id', ''))
                # Normalize schema relation IDs for comparison
                schema_rel_ids = {self.normalize_string(r) for r in schema['relations']}
                if pred_rel_id and pred_rel_id not in schema_rel_ids:
                    schema_violations.append({
                        'triple': pred_triple,
                        'issue': 'relation_not_in_schema',
                        'relation_id': pred_rel_id
                    })
        
        # Check for validation errors in predictions
        for pred_triple in pred_triples:
            if '_errors' in pred_triple:
                for error in pred_triple['_errors']:
                    if error.get('type') == 'validation':
                        schema_violations.append({
                            'triple': pred_triple,
                            'issue': 'validation_error',
                            'messages': error.get('messages', [])
                        })
        
        # Perform optimal matching using Hungarian algorithm
        matches = self.hungarian_matching(pred_triples, gold_triples, entity_name_mapping)
        
        matched_pred_indices = set()
        matched_gold_indices = set()
        
        exact_matched_pred_indices = set()
        exact_matched_gold_indices = set()

        for pred_idx, gold_idx, score, match_type in matches:
            pred_triple = pred_triples[pred_idx]
            gold_triple = gold_triples[gold_idx]
            
            if match_type == 'exact':
                exact_matches += 1
                exact_matched_pred_indices.add(pred_idx)
                exact_matched_gold_indices.add(gold_idx)
                matched_pred_indices.add(pred_idx)
                matched_gold_indices.add(gold_idx)
                matched_pairs.append((pred_triple, gold_triple))
            elif match_type == 'relation_mismatch':
                relation_errors += 1
                relation_mismatches.append({
                    'predicted': pred_triple,
                    'gold': gold_triple,
                    'issue': 'wrong_relation_label'
                })
                # Not a TP: pred is FP, gold is FN
            elif match_type == 'entity_mismatch':
                entity_errors += 1
                # Not a TP: pred is FP, gold is FN
        
        # Find hallucinated and missed triples
        # Non-exact partial matches appear here as errors
        hallucinated = [pred_triples[i] for i in range(len(pred_triples)) if i not in exact_matched_pred_indices]
        missed = [gold_triples[i] for i in range(len(gold_triples)) if i not in exact_matched_gold_indices]
        
        # Calculate metrics, only exact matches are true positives
        tp = exact_matches
        fp = len(pred_triples) - tp
        fn = len(gold_triples) - tp
        
        precision = tp / len(pred_triples) if pred_triples else 0.0
        recall = tp / len(gold_triples) if gold_triples else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        
        metrics = TripleMetrics(
            precision=precision,
            recall=recall,
            f1=f1,
            true_positives=tp,
            false_positives=fp,
            false_negatives=fn,
            total_predicted=len(pred_triples),
            total_gold=len(gold_triples),
            exact_matches=exact_matches,
            entity_errors=entity_errors,
            relation_errors=relation_errors
        )
        
        error_analysis = ErrorAnalysis(
            hallucinated_entities=[],
            missed_entities=[],
            hallucinated_triples=hallucinated,
            missed_triples=missed,
            schema_violations=schema_violations,
            relation_label_mismatches=relation_mismatches,
            entity_boundary_errors=[]
        )
        
        return metrics, error_analysis, matched_pairs
    
    def evaluate_document(self, prediction: Dict[str, Any], gold_data: Dict[str, Any], 
                         schema: Optional[Dict[str, Any]] = None) -> DocumentResult:
        """
        Evaluate a single document prediction against gold data.
        
        Args:
            prediction: Predicted entities and triples
            gold_data: Gold annotations
            schema: Optional schema for validation
            
        Returns:
            DocumentResult with all metrics and error analysis
        """
        # Extract data with safe defaults
        pred_entities = prediction.get('entities', [])
        pred_triples = prediction.get('triples', [])
        gold_entities = gold_data.get('entities', [])
        gold_triples = gold_data.get('gold_triples', [])
        
        # Ensure lists
        if not isinstance(pred_entities, list):
            pred_entities = []
        if not isinstance(pred_triples, list):
            pred_triples = []
        if not isinstance(gold_entities, list):
            gold_entities = []
        if not isinstance(gold_triples, list):
            gold_triples = []
        
        # Evaluate entities
        entity_metrics, matched_pred, matched_gold, entity_errors, pred_to_gold_idx = self.evaluate_entities(
            pred_entities, gold_entities
        )

        # Build comprehensive entity name mapping including all aliases
        entity_mapping = self.build_entity_name_mapping(
            pred_entities, gold_entities, pred_to_gold_idx
        )
        
        # Evaluate triples
        triple_metrics, triple_errors, matched_pairs = self.evaluate_triples(
            pred_triples, gold_triples, entity_mapping, schema
        )
        
        # Combine error analysis
        combined_errors = ErrorAnalysis(
            hallucinated_entities=entity_errors.hallucinated_entities,
            missed_entities=entity_errors.missed_entities,
            hallucinated_triples=triple_errors.hallucinated_triples,
            missed_triples=triple_errors.missed_triples,
            schema_violations=triple_errors.schema_violations,
            relation_label_mismatches=triple_errors.relation_label_mismatches,
            entity_boundary_errors=entity_errors.entity_boundary_errors
        )
        
        # Extract metadata with safe defaults
        metadata = {
            'model': prediction.get('model', 'unknown'),
            'iteration': prediction.get('iteration', 0),
            'prompt_hash': prediction.get('prompt_hash', ''),
            'temperature': prediction.get('temperature', 0.0),
            'two_step': prediction.get('two_step', False),
            'extraction_mode': prediction.get('extraction_mode', ''),
            'tokens_used': prediction.get('tokens_used', 0),
            'latency_ms': prediction.get('latency_ms', 0)
        }
        
        # Get doc_id with fallback
        doc_id = prediction.get('doc_id', prediction.get('id', 'unknown'))
        
        return DocumentResult(
            doc_id=doc_id,
            model=metadata['model'],
            iteration=metadata['iteration'],
            entity_metrics=entity_metrics,
            triple_metrics=triple_metrics,
            error_analysis=combined_errors,
            metadata=metadata,
            matched_triples=matched_pairs
        )


def load_json_file(filepath: Path) -> Dict[str, Any]:
    """
    Load JSON file with error handling.
    
    Args:
        filepath: Path to JSON file
        
    Returns:
        Parsed JSON dictionary
        
    Raises:
        FileNotFoundError: If file doesn't exist
        ValueError: If file is not valid JSON
    """
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            return json.load(f)
    except FileNotFoundError:
        raise FileNotFoundError(f"File not found: {filepath}")
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON in {filepath}: {e}")
    except UnicodeDecodeError as e:
        raise ValueError(f"Encoding error in {filepath}: {e}")
    except Exception as e:
        raise RuntimeError(f"Error loading {filepath}: {e}")


def load_jsonl_file(filepath: Path) -> List[Dict[str, Any]]:
    """
    Load JSONL file (one JSON object per line) with error handling.
    
    Args:
        filepath: Path to JSONL file
        
    Returns:
        List of parsed JSON dictionaries
        
    Raises:
        FileNotFoundError: If file doesn't exist
        ValueError: If file contains invalid JSON
    """
    try:
        data = []
        with open(filepath, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if line:
                    try:
                        data.append(json.loads(line))
                    except json.JSONDecodeError as e:
                        raise ValueError(f"Invalid JSON on line {line_num} of {filepath}: {e}")
        return data
    except FileNotFoundError:
        raise FileNotFoundError(f"File not found: {filepath}")
    except UnicodeDecodeError as e:
        raise ValueError(f"Encoding error in {filepath}: {e}")
    except Exception as e:
        raise RuntimeError(f"Error loading {filepath}: {e}")


def load_schema_file(filepath: Path) -> Dict[str, Any]:
    """
    Load a schema file that can be either JSON or YAML.
    
    Args:
        filepath: Path to the schema file.
        
    Returns:
        Parsed schema dictionary.
        
    Raises:
        ImportError: If YAML file provided but PyYAML not installed
        
    Notes:
        - JSON is loaded with the standard json module.
        - YAML requires the optional PyYAML dependency.
    """
    # Treat .yaml / .yml as YAML, everything else as JSON
    if filepath.suffix in {'.yaml', '.yml'}:
        try:
            import yaml  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "PyYAML is required to load YAML schema files. "
                "Install it with `pip install pyyaml` or provide a JSON schema instead."
            ) from exc
        
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                return yaml.safe_load(f)
        except Exception as e:
            raise RuntimeError(f"Error loading YAML schema from {filepath}: {e}")
    else:
        return load_json_file(filepath)


def aggregate_results(results: List[DocumentResult]) -> Dict[str, Any]:
    """
    Aggregate results across multiple documents.
    
    Args:
        results: List of DocumentResults
        
    Returns:
        Dictionary with aggregated metrics
    """
    if not results:
        return {}
    
    # Aggregate entity metrics
    total_entity_tp = sum(r.entity_metrics.true_positives for r in results)
    total_entity_fp = sum(r.entity_metrics.false_positives for r in results)
    total_entity_fn = sum(r.entity_metrics.false_negatives for r in results)
    total_entity_pred = sum(r.entity_metrics.total_predicted for r in results)
    total_entity_gold = sum(r.entity_metrics.total_gold for r in results)
    
    # Handle case where both predictions and gold are empty across all documents
    if total_entity_pred == 0 and total_entity_gold == 0:
        entity_precision = 1.0
        entity_recall = 1.0
        entity_f1 = 1.0
    else:
        entity_precision = total_entity_tp / total_entity_pred if total_entity_pred > 0 else 0.0
        entity_recall = total_entity_tp / total_entity_gold if total_entity_gold > 0 else 0.0
        entity_f1 = 2 * entity_precision * entity_recall / (entity_precision + entity_recall) if (entity_precision + entity_recall) > 0 else 0.0
    
    # Aggregate triple metrics
    total_triple_tp = sum(r.triple_metrics.true_positives for r in results)
    total_triple_fp = sum(r.triple_metrics.false_positives for r in results)
    total_triple_fn = sum(r.triple_metrics.false_negatives for r in results)
    total_triple_pred = sum(r.triple_metrics.total_predicted for r in results)
    total_triple_gold = sum(r.triple_metrics.total_gold for r in results)
    
    # Handle case where both predictions and gold are empty across all documents
    if total_triple_pred == 0 and total_triple_gold == 0:
        triple_precision = 1.0
        triple_recall = 1.0
        triple_f1 = 1.0
    else:
        triple_precision = total_triple_tp / total_triple_pred if total_triple_pred > 0 else 0.0
        triple_recall = total_triple_tp / total_triple_gold if total_triple_gold > 0 else 0.0
        triple_f1 = 2 * triple_precision * triple_recall / (triple_precision + triple_recall) if (triple_precision + triple_recall) > 0 else 0.0
    
    # Error counts
    total_hallucinated_entities = sum(len(r.error_analysis.hallucinated_entities) for r in results)
    total_missed_entities = sum(len(r.error_analysis.missed_entities) for r in results)
    total_hallucinated_triples = sum(len(r.error_analysis.hallucinated_triples) for r in results)
    total_missed_triples = sum(len(r.error_analysis.missed_triples) for r in results)
    total_schema_violations = sum(len(r.error_analysis.schema_violations) for r in results)
    total_relation_mismatches = sum(len(r.error_analysis.relation_label_mismatches) for r in results)
    
    return {
        'num_documents': len(results),
        'entity_metrics': {
            'precision': entity_precision,
            'recall': entity_recall,
            'f1': entity_f1,
            'true_positives': total_entity_tp,
            'false_positives': total_entity_fp,
            'false_negatives': total_entity_fn,
            'total_predicted': total_entity_pred,
            'total_gold': total_entity_gold
        },
        'triple_metrics': {
            'precision': triple_precision,
            'recall': triple_recall,
            'f1': triple_f1,
            'true_positives': total_triple_tp,
            'false_positives': total_triple_fp,
            'false_negatives': total_triple_fn,
            'total_predicted': total_triple_pred,
            'total_gold': total_triple_gold
        },
        'error_counts': {
            'hallucinated_entities': total_hallucinated_entities,
            'missed_entities': total_missed_entities,
            'hallucinated_triples': total_hallucinated_triples,
            'missed_triples': total_missed_triples,
            'schema_violations': total_schema_violations,
            'relation_label_mismatches': total_relation_mismatches
        }
    }


def compare_runs(results_by_run: Dict[str, List[DocumentResult]]) -> Dict[str, Any]:
    """
    Compare results across multiple runs (for consistency analysis).
    
    Only computes consistency when all runs for a document come from the same model,
    to avoid mixing cross-model differences with run-to-run variability.
    
    Args:
        results_by_run: Dictionary mapping run_id to list of DocumentResults
        
    Returns:
        Consistency analysis dictionary
    """
    # Group by document
    docs_by_id = defaultdict(list)
    for run_id, results in results_by_run.items():
        for result in results:
            docs_by_id[result.doc_id].append((run_id, result))
    
    consistency_analysis = {}
    
    for doc_id, run_results in docs_by_id.items():
        # Need at least two runs for a consistency signal
        if len(run_results) < 2:
            continue

        # Only compute consistency when all runs for this document come
        # from the same model. This prevents cross-model differences
        # from being interpreted as run-to-run variability.
        models_for_doc = {r.model for _, r in run_results}
        if len(models_for_doc) != 1:
            continue
        
        # Compare F1 scores across runs
        entity_f1_scores = [r.entity_metrics.f1 for _, r in run_results]
        triple_f1_scores = [r.triple_metrics.f1 for _, r in run_results]
        
        entity_f1_mean = sum(entity_f1_scores) / len(entity_f1_scores)
        triple_f1_mean = sum(triple_f1_scores) / len(triple_f1_scores)
        
        # Use statistics.stdev for better numerical stability
        entity_f1_std = statistics.stdev(entity_f1_scores) if len(entity_f1_scores) > 1 else 0.0
        triple_f1_std = statistics.stdev(triple_f1_scores) if len(triple_f1_scores) > 1 else 0.0
        
        consistency_analysis[doc_id] = {
            'num_runs': len(run_results),
            'entity_f1_mean': entity_f1_mean,
            'entity_f1_std': entity_f1_std,
            'entity_f1_range': (min(entity_f1_scores), max(entity_f1_scores)),
            'triple_f1_mean': triple_f1_mean,
            'triple_f1_std': triple_f1_std,
            'triple_f1_range': (min(triple_f1_scores), max(triple_f1_scores))
        }
    
    return consistency_analysis


def format_triple(triple: Dict[str, Any]) -> str:
    """Format a triple for display."""
    subj = triple.get('subject', '?')
    pred = triple.get('predicate', '?')
    obj = triple.get('object', '?')
    return f"({subj}) --[{pred}]--> ({obj})"


def generate_manual_review_file(
    gold_by_id: Dict[str, Dict[str, Any]],
    results_by_file: Dict[str, List[DocumentResult]],
    predictions_by_file: Dict[str, List[Dict[str, Any]]],
    output_path: Path
):
    """
    Generate a human-readable text file for manual review.
    
    Args:
        gold_by_id: Dictionary mapping doc_id to gold data
        results_by_file: Dictionary mapping file_key to list of DocumentResults
        predictions_by_file: Dictionary mapping file_key to list of predictions
        output_path: Path to output text file
    """
    with open(output_path, 'w', encoding='utf-8') as f:
        # Group results by document
        docs_by_id = defaultdict(dict)
        for file_key, results in results_by_file.items():
            for result in results:
                docs_by_id[result.doc_id][file_key] = result
        
        # Process each document
        for doc_id in sorted(docs_by_id.keys()):
            gold_data = gold_by_id.get(doc_id, {})
            results = docs_by_id[doc_id]
            
            # Write separator
            f.write("=" * 100 + "\n")
            f.write(f"DOCUMENT: {doc_id}\n")
            f.write("=" * 100 + "\n\n")
            
            # Write original text if available
            original_text = gold_data.get('text', gold_data.get('original_text', ''))
            if original_text:
                f.write("ORIGINAL TEXT:\n")
                f.write("-" * 100 + "\n")
                # Wrap text at 100 characters for readability
                wrapped = textwrap.fill(original_text, width=100)
                f.write(wrapped + "\n")
                f.write("-" * 100 + "\n\n")
            
            # Write gold standard entities
            gold_entities = gold_data.get('entities', [])
            f.write(f"GOLD STANDARD ENTITIES ({len(gold_entities)} total):\n")
            f.write("-" * 100 + "\n")
            if gold_entities:
                for i, entity in enumerate(gold_entities, 1):
                    entity_str = entity.get('name', '?')
                    entity_type = entity.get('type', entity.get('entity_type', ''))
                    if entity_type:
                        entity_str += f" [{entity_type}]"
                    aliases = entity.get('alias', [])
                    if aliases:
                        entity_str += f" (aliases: {', '.join(aliases)})"
                    f.write(f"{i}. {entity_str}\n")
            else:
                f.write("(none)\n")
            f.write("\n")
            
            # Write gold standard triples
            gold_triples = gold_data.get('gold_triples', [])
            f.write(f"GOLD STANDARD TRIPLES ({len(gold_triples)} total):\n")
            f.write("-" * 100 + "\n")
            if gold_triples:
                for i, triple in enumerate(gold_triples, 1):
                    f.write(f"{i}. {format_triple(triple)}\n")
            else:
                f.write("(none)\n")
            f.write("\n")
            
            # Write results for each model/run
            for file_key in sorted(results.keys()):
                result = results[file_key]
                
                f.write("=" * 100 + "\n")
                f.write(f"MODEL/RUN: {file_key}\n")
                f.write(f"Model: {result.model} | Iteration: {result.iteration}\n")
                f.write(f"Entity F1: {result.entity_metrics.f1:.3f} | Triple F1: {result.triple_metrics.f1:.3f}\n")
                f.write("=" * 100 + "\n\n")
                
                # === ENTITIES SECTION ===
                
                # Get predicted entities from the predictions data
                pred_data = None
                if file_key in predictions_by_file:
                    for pred in predictions_by_file[file_key]:
                        if pred.get('doc_id', pred.get('id', '')) == result.doc_id:
                            pred_data = pred
                            break
                
                pred_entities = pred_data.get('entities', []) if pred_data else []
                hallucinated_entities = result.error_analysis.hallucinated_entities
                missed_entities = result.error_analysis.missed_entities
                
                # Matched entities are those not in hallucinated list
                matched_entities = [e for e in pred_entities if e not in hallucinated_entities]
                
                f.write(f"✓ MATCHED ENTITIES ({len(matched_entities)} total):\n")
                f.write("-" * 100 + "\n")
                if matched_entities:
                    for i, entity in enumerate(matched_entities, 1):
                        entity_str = entity.get('name', '?')
                        entity_type = entity.get('type', entity.get('entity_type', ''))
                        if entity_type:
                            entity_str += f" [{entity_type}]"
                        aliases = entity.get('alias', [])
                        if aliases:
                            entity_str += f" (aliases: {', '.join(aliases)})"
                        f.write(f"{i}. {entity_str}\n")
                else:
                    f.write("(none)\n")
                f.write("\n")
                
                # Hallucinated entities (false positives)
                f.write(f"✗ HALLUCINATED ENTITIES (not in gold) ({len(hallucinated_entities)} total):\n")
                f.write("-" * 100 + "\n")
                if hallucinated_entities:
                    for i, entity in enumerate(hallucinated_entities, 1):
                        entity_str = entity.get('name', '?')
                        entity_type = entity.get('type', entity.get('entity_type', ''))
                        if entity_type:
                            entity_str += f" [{entity_type}]"
                        aliases = entity.get('alias', [])
                        if aliases:
                            entity_str += f" (aliases: {', '.join(aliases)})"
                        f.write(f"{i}. {entity_str}\n")
                else:
                    f.write("(none)\n")
                f.write("\n")
                
                # Missed entities (false negatives)
                f.write(f" MISSED ENTITIES (in gold, not extracted) ({len(missed_entities)} total):\n")
                f.write("-" * 100 + "\n")
                if missed_entities:
                    for i, entity in enumerate(missed_entities, 1):
                        entity_str = entity.get('name', '?')
                        entity_type = entity.get('type', entity.get('entity_type', ''))
                        if entity_type:
                            entity_str += f" [{entity_type}]"
                        aliases = entity.get('alias', [])
                        if aliases:
                            entity_str += f" (aliases: {', '.join(aliases)})"
                        f.write(f"{i}. {entity_str}\n")
                else:
                    f.write("(none)\n")
                f.write("\n")
                
                # Entity boundary errors
                boundary_errors = result.error_analysis.entity_boundary_errors
                if boundary_errors:
                    f.write(f" ENTITY BOUNDARY MISMATCHES ({len(boundary_errors)} total):\n")
                    f.write("-" * 100 + "\n")
                    for i, error in enumerate(boundary_errors, 1):
                        pred_entity = error['predicted']
                        gold_entity = error['gold']
                        f.write(f"{i}. PRED: {pred_entity.get('name', '?')}\n")
                        f.write(f"   GOLD: {gold_entity.get('name', '?')}\n")
                    f.write("\n")
                
                # === TRIPLES SECTION ===
                
                # Matched triples
                matched = result.matched_triples
                f.write(f" MATCHED TRIPLES ({len(matched)} total):\n")
                f.write("-" * 100 + "\n")
                if matched:
                    for i, (pred, gold) in enumerate(matched, 1):
                        f.write(f"{i}. PRED: {format_triple(pred)}\n")
                        # Only show gold if different from pred
                        if format_triple(pred) != format_triple(gold):
                            f.write(f"   GOLD: {format_triple(gold)}\n")
                else:
                    f.write("(none)\n")
                f.write("\n")
                
                # Hallucinated triples (false positives)
                hallucinated = result.error_analysis.hallucinated_triples
                f.write(f" HALLUCINATED TRIPLES (not in gold) ({len(hallucinated)} total):\n")
                f.write("-" * 100 + "\n")
                if hallucinated:
                    for i, triple in enumerate(hallucinated, 1):
                        f.write(f"{i}. {format_triple(triple)}\n")
                else:
                    f.write("(none)\n")
                f.write("\n")
                
                # Missed triples (false negatives)
                missed = result.error_analysis.missed_triples
                f.write(f" MISSED TRIPLES (in gold, not extracted) ({len(missed)} total):\n")
                f.write("-" * 100 + "\n")
                if missed:
                    for i, triple in enumerate(missed, 1):
                        f.write(f"{i}. {format_triple(triple)}\n")
                else:
                    f.write("(none)\n")
                f.write("\n")
                
                # Relation mismatches
                relation_errors = result.error_analysis.relation_label_mismatches
                if relation_errors:
                    f.write(f" RELATION LABEL MISMATCHES ({len(relation_errors)} total):\n")
                    f.write("-" * 100 + "\n")
                    for i, error in enumerate(relation_errors, 1):
                        f.write(f"{i}. PRED: {format_triple(error['predicted'])}\n")
                        f.write(f"   GOLD: {format_triple(error['gold'])}\n")
                    f.write("\n")
                
                # Schema violations
                schema_errors = result.error_analysis.schema_violations
                if schema_errors:
                    f.write(f" SCHEMA VIOLATIONS ({len(schema_errors)} total):\n")
                    f.write("-" * 100 + "\n")
                    for i, error in enumerate(schema_errors, 1):
                        f.write(f"{i}. {format_triple(error['triple'])}\n")
                        f.write(f"   Issue: {error['issue']}\n")
                    f.write("\n")
                
            f.write("\n\n")
    
    print(f"Manual review file saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description='Evaluate knowledge graph extraction results',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Evaluate single prediction file against gold data
  python kg_evaluator.py --predictions pred.jsonl --gold gold.jsonl --output results.json
  
  # Evaluate multiple prediction files (different models/runs)
  python kg_evaluator.py --predictions model1.jsonl model2.jsonl --gold gold.jsonl --output comparison.json
  
  # With schema validation
  python kg_evaluator.py --predictions pred.jsonl --gold gold.jsonl --schema schema.json --output results.json
  
  # Generate manual review file
  python kg_evaluator.py --predictions pred.jsonl --gold gold.jsonl --output results.json --manual-review review.txt
        """
    )
    
    parser.add_argument('--predictions', nargs='+', required=True,
                       help='Path(s) to prediction file(s) (JSON or JSONL)')
    parser.add_argument('--gold', required=True,
                       help='Path to gold annotations file (JSON or JSONL)')
    parser.add_argument('--schema', help='Path to schema file (optional, JSON or YAML)')
    parser.add_argument('--output', required=True,
                       help='Path to output results file (JSON)')
    parser.add_argument('--manual-review',
                       help='Path to output manual review file (TXT)')
    parser.add_argument('--allow-partial-match', action='store_true',
                       help='Enable substring entity matching; partial matches are '
                            'reported as boundary errors but never count as true positives')
    parser.add_argument('--detailed-errors', action='store_true',
                       help='Include detailed error examples in output')
    
    args = parser.parse_args()
    
    # Initialize evaluator (always case insensitive now)
    evaluator = KGEvaluator(
        allow_partial_entity_match=args.allow_partial_match
    )
    
    print("Loading gold data...")
    # Load gold data
    gold_path = Path(args.gold)
    if gold_path.suffix == '.jsonl':
        gold_data_list = load_jsonl_file(gold_path)
    else:
        gold_data_list = [load_json_file(gold_path)]
    
    # Create mapping doc_id -> gold_data (with fallback for 'id' field)
    gold_by_id = {}
    for g in gold_data_list:
        doc_id = g.get('id', g.get('doc_id', ''))
        if doc_id:
            gold_by_id[doc_id] = g
        else:
            print(f"Warning: Gold data entry missing both 'id' and 'doc_id' fields, skipping")
    
    print(f"Loaded {len(gold_by_id)} gold documents")
    
    # Load schema if provided
    schema = None
    if args.schema:
        print(f"Loading schema from {args.schema}...")
        schema = load_schema_file(Path(args.schema))
        print("Schema loaded")
    
    # Process all prediction files
    all_results = {}
    all_predictions = {}  # Store original predictions for manual review
    
    for pred_file in args.predictions:
        pred_path = Path(pred_file)
        print(f"\nProcessing {pred_path}...")
        
        # Load predictions
        if pred_path.suffix == '.jsonl':
            predictions = load_jsonl_file(pred_path)
        else:
            predictions = [load_json_file(pred_path)]
        
        print(f"  Loaded {len(predictions)} predictions")
        
        # Store predictions - use parent dir + filename to make unique
        if pred_path.parent.name and pred_path.parent.name != '.':
            file_key = f"{pred_path.parent.name}/{pred_path.stem}"
        else:
            file_key = pred_path.stem
        all_predictions[file_key] = predictions
        
        # Evaluate each prediction
        results = []
        for pred in predictions:
            doc_id = pred.get('doc_id', pred.get('id', ''))
            if not doc_id:
                print(f"  Warning: Prediction missing both 'doc_id' and 'id' fields, skipping")
                continue
            if doc_id not in gold_by_id:
                print(f"  Warning: No gold data found for doc_id '{doc_id}', skipping")
                continue
            
            result = evaluator.evaluate_document(pred, gold_by_id[doc_id], schema)
            results.append(result)
        
        print(f"  Evaluated {len(results)} documents")
        
        # Store results - use parent dir + filename to make unique
        if pred_path.parent.name and pred_path.parent.name != '.':
            file_key = f"{pred_path.parent.name}/{pred_path.stem}"
        else:
            file_key = pred_path.stem
        all_results[file_key] = results
    
    # Aggregate results for each file
    print("\nAggregating results...")
    aggregated_results = {}
    for file_key, results in all_results.items():
        aggregated_results[file_key] = aggregate_results(results)
    
    # Consistency analysis if multiple runs
    consistency = {}
    if len(all_results) > 1:
        print("Computing consistency analysis...")
        consistency = compare_runs(all_results)
        print(f"  Consistency computed for {len(consistency)} documents")
    
    # Prepare output
    output = {
        'evaluation_config': {
            'case_sensitive': False,  # Always false now
            'partial_entity_match': args.allow_partial_match,
            'num_prediction_files': len(args.predictions),
            'hungarian_matching': True,  # New feature
            'empty_document_f1': 1.0  # Empty-on-both-sides corpus only; otherwise 0.0
        },
        'aggregated_results': aggregated_results
    }
    
    if consistency:
        output['consistency_analysis'] = consistency
    
    # Add detailed results if requested
    if args.detailed_errors:
        print("Including detailed error analysis...")
        detailed = {}
        for file_key, results in all_results.items():
            detailed[file_key] = [asdict(r) for r in results]
        output['detailed_results'] = detailed
    
    # Save JSON output
    output_path = Path(args.output)
    print(f"\nSaving results to {output_path}...")
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    
    print(f"\nEvaluation complete!")
    print(f"Results saved to: {output_path}")
    
    # Generate manual review file if requested
    if args.manual_review:
        review_path = Path(args.manual_review)
        print(f"\nGenerating manual review file...")
        generate_manual_review_file(gold_by_id, all_results, all_predictions, review_path)
    
    print(f"\nSummary:")
    for file_key, agg in aggregated_results.items():
        print(f"\n{file_key}:")
        print(f"  Entity F1: {agg['entity_metrics']['f1']:.3f}")
        print(f"  Triple F1: {agg['triple_metrics']['f1']:.3f}")
        print(f"  Documents: {agg['num_documents']}")


if __name__ == '__main__':
    main()