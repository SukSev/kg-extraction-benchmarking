"""LLM-based entity and relation extraction"""
import json
import logging
from typing import Dict, List, Optional, Tuple

from pydantic import BaseModel, Field

from ..models.entities import create_dynamic_entity_model
from ..models.responses import (
    RelationExtractionResponse,
    create_constrained_relation_response,
    create_dynamic_general_response,
    create_constrained_general_response,
)
from ..schema.prompts import PromptLoader
from .client import OutlinesModelClient

logger = logging.getLogger(__name__)


def truncate_text(text: str, max_chars: int) -> Tuple[str, bool]:
    """Truncate text to max_chars, returns (text, was_truncated)"""
    if len(text) <= max_chars:
        return text, False
    logger.debug(f"Truncating text from {len(text)} to {max_chars} chars")
    return text[:max_chars] + "...", True

def render_types_for_prompt(schema: Dict) -> str:
    types = schema.get("entity_types", {})

    if isinstance(types, dict):
        return "\n".join([f"- {k} ({v})" for k, v in types.items()])
    else:
        return "\n".join([f"- {t}" for t in types])


def extract_entities_llm(
    client: OutlinesModelClient,
    text: str,
    entity_prompt: Dict,
    model: str,
    temperature: float,
    top_p: float = 1.0,
    seed: Optional[int] = None,
    max_tokens: Optional[int] = None,
    constrain: bool = False
) -> Tuple[List[Dict], Dict[str, str], int, int]:
    """
    Extract entities using LLM.
    
    Returns:
        - validated_entities: List[Dict]
        - entity_type_map: Dict[str, str] (name -> type)
        - tokens_used: int
        - latency_ms: int
    """
    entity_schema = entity_prompt.get("schema")
    
    logger.debug("Extracting entities with LLM")
    
    DynamicEntity = create_dynamic_entity_model(entity_schema)
    
    class DynamicEntityResponse(BaseModel):
        entities: List[DynamicEntity] = Field(default_factory=list)
    
    entity_schema = entity_prompt.get("schema", {})
    type_block = render_types_for_prompt(entity_schema)

    ent_full_prompt = PromptLoader.render_runtime(entity_prompt["text"], text=text)

    if constrain:
        logger.info("Using Enum-constrained entity types during generation")

    logger.debug(f"Entity prompt:\n{ent_full_prompt}")
    ent_resp = client.complete_structured(
        ent_full_prompt,
        model,
        DynamicEntityResponse,
        temperature=temperature,
        top_p=top_p,
        seed=seed,
        max_tokens=max_tokens,
        constrain=constrain
    )
    
    ent_response: DynamicEntityResponse = ent_resp["parsed_response"]
    
    # Validate entities and build lookup
    validated_entities = []
    entity_type_map = {}  # name -> type for relation validation
    
    for entity in ent_response.entities:
        is_valid, errors = entity.validate_against_schema(entity_schema)
        entity_dict = entity.model_dump()
        
        # Convert enums to strings
        entity_type = entity.type.value
        entity_dict["type"] = entity_type
        
        # Track entity type for relation validation
        entity_type_map[entity.name.lower()] = entity_type
        
        if not is_valid:
            entity_dict["_errors"] = [{"type": "validation", "messages": errors}]
            logger.warning(f"Entity validation failed: {errors}")
        
        validated_entities.append(entity_dict)
    
    logger.info(f"LLM extracted {len(validated_entities)} entities")
    
    return validated_entities, entity_type_map, ent_resp["tokens_used"], ent_resp["latency_ms"]


def extract_relations_llm(
    client: OutlinesModelClient,
    text: str,
    entities: List[Dict],
    entity_type_map: Dict[str, str],
    relation_prompt: Dict,
    model: str,
    temperature: float,
    top_p: float = 1.0,
    seed: Optional[int] = None,
    max_tokens: Optional[int] = None,
    constrain_relations: bool = False
) -> Tuple[List[Dict], List[Dict], int, int]:
    """
    Extract relations using LLM.

    Args:
        client: LLM client
        text: Input text
        entities: List of extracted entities
        entity_type_map: Mapping from entity name to type
        relation_prompt: Relation extraction prompt
        model: Model name
        temperature: Sampling temperature
        constrain_relations: If True, use Enum-constrained predicate field
            so the LLM can only output predicates from the relation schema.

    Returns:
        - validated_triples: List[Dict]
        - new_relations_proposed: List[Dict]
        - tokens_used: int
        - latency_ms: int
    """
    if not entities:
        logger.info("No entities found, skipping relation extraction")
        return [], [], 0, 0
    
    logger.debug(f"Extracting relations with LLM for {len(entities)} entities")
    
    relation_schema = relation_prompt.get("relation_schema")
    # Precompute mapping from relation label -> DocRED relation ID for later attachment
    label_to_relation_id = {}
    if relation_schema:
        relations = relation_schema.get("relations", {})
        label_to_relation_id = {
            (info.get("label") or "").strip().lower(): rel_id
            for rel_id, info in relations.items()
            if info.get("label")
        }
    
    ent_block = "\n".join([f"- {json.dumps(e)}" for e in entities])

    rel_full_prompt = PromptLoader.render_runtime(
        relation_prompt["text"], text=text, entity_block=ent_block
    )

    # Choose response model: constrained (Enum predicate) or unconstrained
    if constrain_relations and relation_schema:
        response_model = create_constrained_relation_response(relation_schema)
        logger.info("Using Enum-constrained relation predicates during generation")
    else:
        response_model = RelationExtractionResponse

    logger.debug(f"Relation prompt:\n{rel_full_prompt}")
    rel_resp = client.complete_structured(
        rel_full_prompt,
        model,
        response_model,
        temperature=temperature,
        top_p=top_p,
        seed=seed,
        max_tokens=max_tokens,
        constrain=constrain_relations
    )

    rel_response = rel_resp["parsed_response"]

    # Validate relations against schema
    validated_triples = []
    new_relations_proposed = []

    for triple in rel_response.triples:
        triple_dict = triple.model_dump()

        # When constrained, the predicate is an Enum — convert to string
        predicate_value = triple.predicate
        if hasattr(predicate_value, 'value'):
            predicate_value = predicate_value.value
            triple_dict["predicate"] = predicate_value

        # Get entity types for validation
        subject_type = entity_type_map.get(triple.subject.lower())
        object_type = entity_type_map.get(triple.object.lower())

        # Attach DocRED relation_id based on predicate label when using known relations
        is_new = getattr(triple, 'is_new_relation', False)
        if not is_new and label_to_relation_id:
            predicate_lower = predicate_value.lower()
            rel_id = label_to_relation_id.get(predicate_lower)
            if rel_id:
                triple_dict["relation_id"] = rel_id

        # Validate relation (post-hoc validation still useful for domain/range etc.)
        if relation_schema and not constrain_relations:
            is_valid, errors = triple.validate_against_schema(
                relation_schema, subject_type, object_type
            )

            if not is_valid:
                triple_dict["_errors"] = [{"type": "validation", "messages": errors}]
                logger.warning(f"Relation validation failed: {errors}")

            # Track new relations
            if is_new:
                type_pair = f"{subject_type}_to_{object_type}" if (subject_type and object_type) else "unknown_to_unknown"
                new_relations_proposed.append({
                    "predicate": predicate_value,
                    "type_pair": type_pair,
                    "subject": triple.subject,
                    "object": triple.object,
                    "relation_id": getattr(triple, 'relation_id', None)
                })

        # Ensure constrained triples also have the standard fields
        if constrain_relations:
            triple_dict.setdefault("relation_id", None)
            triple_dict.setdefault("is_new_relation", False)

        validated_triples.append(triple_dict)
    
    logger.info(f"LLM extracted {len(validated_triples)} relations")
    if new_relations_proposed:
        logger.info(f"Proposed {len(new_relations_proposed)} new relations")
    
    return validated_triples, new_relations_proposed, rel_resp["tokens_used"], rel_resp["latency_ms"]


def extract_two_step_llm(
    client: OutlinesModelClient,
    text: str,
    entity_prompt: Dict,
    relation_prompt: Dict,
    model: str,
    temperature: float,
    truncate_chars: int,
    top_p: float = 1.0,
    seed: Optional[int] = None,
    max_tokens: Optional[int] = None,
    constrain_relations: bool = False
) -> Dict:
    """
    Extract KG in two steps using LLM for both entities and relations.
    
    Returns dict with:
        - triples: List[Dict]
        - entities: List[Dict]
        - new_relations_proposed: List[Dict]
        - tokens_used: int
        - latency_ms: int
        - was_truncated: bool
    """
    # Truncate text if needed
    text, was_truncated = truncate_text(text, truncate_chars)
    if was_truncated:
        logger.warning(f"Text truncated to {truncate_chars} chars")
    
    # Step 1: Extract entities
    entities, entity_type_map, ent_tokens, ent_latency = extract_entities_llm(
        client, text, entity_prompt, model, temperature, top_p=top_p, seed=seed,
        max_tokens=max_tokens, constrain=constrain_relations
    )

    # Step 2: Extract relations (only if entities found)
    triples, new_relations, rel_tokens, rel_latency = extract_relations_llm(
        client, text, entities, entity_type_map, relation_prompt, model, temperature,
        top_p=top_p, seed=seed, max_tokens=max_tokens,
        constrain_relations=constrain_relations
    )
    
    return {
        "entities": entities,
        "triples": triples,
        "new_relations_proposed": new_relations,
        "tokens_used": ent_tokens + rel_tokens,
        "latency_ms": ent_latency + rel_latency,
        "was_truncated": was_truncated
    }


def extract_single_step_llm(
    client: OutlinesModelClient,
    text: str,
    general_prompt: Dict,
    model: str,
    temperature: float,
    truncate_chars: int,
    top_p: float = 1.0,
    seed: Optional[int] = None,
    max_tokens: Optional[int] = None,
    constrain_relations: bool = False
) -> Dict:
    """
    Extract entities and relations in one step using the general prompt.
    """
    # Truncate text
    text, was_truncated = truncate_text(text, truncate_chars)
    if was_truncated:
        logger.warning(f"Text truncated to {truncate_chars} chars")

    logger.debug("Extracting entities + relations using general prompt")

    full_prompt = PromptLoader.render_runtime(general_prompt["text"], text=text)

    # Choose response model. Entity types are always Enum-constrained (matching
    # the two-step path); relation predicates additionally are when configured.
    entity_schema = general_prompt.get("entity_schema")
    relation_schema = general_prompt.get("relation_schema")
    if constrain_relations and relation_schema:
        response_model = create_constrained_general_response(entity_schema, relation_schema)
        logger.info("Using Enum-constrained entity types and relation predicates during generation")
    else:
        response_model = create_dynamic_general_response(entity_schema)
        logger.debug("Entity types validated post-hoc; predicates unconstrained")

    logger.debug(f"General prompt:\n{full_prompt}")
    resp = client.complete_structured(
        full_prompt,
        model,
        response_model,
        temperature=temperature,
        top_p=top_p,
        seed=seed,
        max_tokens=max_tokens,
        constrain=constrain_relations
    )

    parsed = resp["parsed_response"]

    def _type_value(t):
        # DynamicEntity stores Enum instances; static Entity stores plain str.
        return t.value if hasattr(t, "value") else t

    # Build entity type map (entities are Pydantic models). Store plain strings
    # so downstream type_pair tags read as e.g. "PER_to_ORG", not "EntityType.PER_...".
    entity_type_map = {
        e.name.lower(): _type_value(e.type)
        for e in parsed.entities
    }

    # Validate entities (optional but recommended for consistency)
    validated_entities = []

    for entity in parsed.entities:
        entity_dict = entity.model_dump()
        entity_dict["type"] = _type_value(entity.type)

        if entity_schema:
            is_valid, errors = entity.validate_against_schema(entity_schema)
            if not is_valid:
                entity_dict["_errors"] = [{"type": "validation", "messages": errors}]
                logger.warning(f"Entity validation failed: {errors}")

        validated_entities.append(entity_dict)

    # Validate relations (triples are Pydantic models)
    validated_triples = []
    new_relations = []

    relation_schema = general_prompt.get("relation_schema")
    # Precompute mapping from relation label -> DocRED relation ID
    label_to_relation_id = {}
    if relation_schema:
        relations = relation_schema.get("relations", {})
        label_to_relation_id = {
            (info.get("label") or "").strip().lower(): rel_id
            for rel_id, info in relations.items()
            if info.get("label")
        }
    
    for triple in parsed.triples:
        triple_dict = triple.model_dump()

        # When constrained, the predicate is an Enum — convert to string
        predicate_value = triple.predicate
        if hasattr(predicate_value, 'value'):
            predicate_value = predicate_value.value
            triple_dict["predicate"] = predicate_value

        subject_type = entity_type_map.get(triple.subject.lower())
        object_type = entity_type_map.get(triple.object.lower())

        # Validate against schema (skip predicate check when already constrained)
        if relation_schema and not constrain_relations:
            is_valid, errors = triple.validate_against_schema(
                relation_schema, subject_type, object_type
            )

            if not is_valid:
                triple_dict["_errors"] = [{"type": "validation", "messages": errors}]
                logger.warning(f"Relation validation failed: {errors}")

        # Attach DocRED relation_id for known (non-new) relations
        is_new = getattr(triple, 'is_new_relation', False)
        if not is_new and label_to_relation_id:
            predicate_lower = predicate_value.lower()
            rel_id = label_to_relation_id.get(predicate_lower)
            if rel_id:
                triple_dict["relation_id"] = rel_id

        # Track new relations
        if is_new:
            new_relations.append({
                "predicate": predicate_value,
                "type_pair": (
                    f"{subject_type}_to_{object_type}"
                    if subject_type and object_type
                    else "unknown_to_unknown"
                ),
                "subject": triple.subject,
                "object": triple.object,
                "relation_id": getattr(triple, 'relation_id', None)
            })

        # Ensure constrained triples also have the standard fields
        if constrain_relations:
            triple_dict.setdefault("relation_id", None)
            triple_dict.setdefault("is_new_relation", False)

        validated_triples.append(triple_dict)

    logger.info(f"LLM extracted {len(validated_entities)} entities and {len(validated_triples)} relations")
    if new_relations:
        logger.info(f"Proposed {len(new_relations)} new relations")

    return {
        "entities": validated_entities,
        "triples": validated_triples,
        "new_relations_proposed": new_relations,
        "tokens_used": resp["tokens_used"],
        "latency_ms": resp["latency_ms"],
        "was_truncated": was_truncated
    }