"""GLiNER-based entity extraction"""
import logging
import time
from typing import Dict, List, Optional, Tuple

from gliner import GLiNER

from ..utils.text import normalize_name as _normalize_name

logger = logging.getLogger(__name__)


class GLiNERExtractor:
    """GLiNER-based entity extractor for knowledge graphs"""
    
    def __init__(self, model_name: str = "urchade/gliner_large-v2.1", device: str = "cpu"):
        """
        Initialize GLiNER model.
        
        Args:
            model_name: HuggingFace model identifier
            device: Device to run on ('cpu', 'cuda', 'mps')
        """
        logger.info(f"Loading GLiNER model: {model_name}")
        try:
            self.model = GLiNER.from_pretrained(model_name)
            self.model.to(device)
            self.device = device
            logger.info(f" GLiNER model loaded on {device}")
        except Exception as e:
            logger.error(f"Failed to load GLiNER model: {e}")
            raise
    
    def extract_entities(
        self,
        text: str,
        entity_labels: List[str],
        threshold: float = 0.5,
        flat_ner: bool = True
    ) -> Tuple[List[Dict], int]:
        """
        Extract entities from text using GLiNER.
        
        Args:
            text: Input text
            entity_labels: List of entity types to extract (e.g., ["person", "organization"])
            threshold: Confidence threshold (0.0-1.0)
            flat_ner: If True, resolve overlapping entities
        
        Returns:
            Tuple of (entities_list, latency_ms)
        """
        t0 = time.time()
        
        try:
            # Run GLiNER prediction
            entities = self.model.predict_entities(
                text,
                entity_labels,
                threshold=threshold,
                flat_ner=flat_ner
            )
            
            latency_ms = int((time.time() - t0) * 1000)
            
            logger.debug(f"GLiNER extracted {len(entities)} entities in {latency_ms}ms")
            
            return entities, latency_ms
            
        except Exception as e:
            logger.error(f"GLiNER extraction failed: {e}")
            raise
    
    def map_to_schema(
        self,
        gliner_entities: List[Dict],
        entity_schema: Dict,
        label_to_type_map: Optional[Dict[str, str]] = None
    ) -> List[Dict]:
        """
        Map GLiNER entities to schema-compliant entity format (DocRED-compatible).
        
        Args:
            gliner_entities: Raw GLiNER output
            entity_schema: Entity schema dict
            label_to_type_map: Mapping from GLiNER labels to DocRED entity types
                e.g., {"person": "PER", "organization": "ORG", "location": "LOC"}
        
        Returns:
            List of schema-compliant entity dicts
        """
        if label_to_type_map is None:
            # Default mapping - GLiNER labels to DocRED types
            label_to_type_map = self._create_default_type_mapping(entity_schema)
        
        mapped_entities = []
        
        for entity in gliner_entities:
            gliner_label = entity["label"].lower()
            
            # Find matching entity type
            entity_type = label_to_type_map.get(gliner_label)
            if not entity_type:
                logger.warning(f"No type mapping for GLiNER label '{gliner_label}', skipping")
                continue
            
            # Validate type is in schema
            allowed_types = entity_schema.get("entity_types", [])
            if entity_type not in allowed_types:
                logger.warning(f"Entity type '{entity_type}' not in schema, skipping")
                continue
            
            # Create schema-compliant entity (DocRED format)
            mapped_entity = {
                "name": _normalize_name(entity["text"]),
                "type": entity_type,
                "alias": [],
                "source": [
                    {
                        "start": entity["start"],
                        "end": entity["end"]
                    }
                ]
            }
            
            mapped_entities.append(mapped_entity)
        
        logger.debug(f"Mapped {len(mapped_entities)} entities to schema")
        
        return mapped_entities
    
    def _create_default_type_mapping(self, entity_schema: Dict) -> Dict[str, str]:
        """Create default label-to-type mapping for DocRED format"""
        mapping = {}
        
        # Get allowed entity types from schema
        entity_types = entity_schema.get("entity_types", [])
        
        # Map GLiNER labels to DocRED types
        if "PER" in entity_types:
            mapping["person"] = "PER"
            mapping["people"] = "PER"
        if "ORG" in entity_types:
            mapping["organization"] = "ORG"
            mapping["company"] = "ORG"
            mapping["org"] = "ORG"
        if "LOC" in entity_types:
            mapping["location"] = "LOC"
            mapping["place"] = "LOC"
            mapping["loc"] = "LOC"
        if "TIME" in entity_types:
            mapping["time"] = "TIME"
            mapping["date"] = "TIME"
        if "NUM" in entity_types:
            mapping["number"] = "NUM"
            mapping["num"] = "NUM"
        if "MISC" in entity_types:
            mapping["misc"] = "MISC"
            mapping["miscellaneous"] = "MISC"
        
        logger.debug(f"Created default type mapping: {mapping}")
        
        return mapping


def extract_with_gliner(
    text: str,
    entity_schema: Dict,
    gliner_model: GLiNERExtractor,
    entity_labels: Optional[List[str]] = None,
    label_to_type_map: Optional[Dict[str, str]] = None,
    threshold: float = 0.5,
    truncate_chars: Optional[int] = None
) -> Dict:
    """
    Extract entities using GLiNER and map to schema.
    
    Args:
        text: Input text
        entity_schema: Entity schema dict
        gliner_model: Initialized GLiNERExtractor
        entity_labels: List of GLiNER labels to extract (if None, infers from schema)
        label_to_type_map: Custom mapping from GLiNER labels to DocRED entity types
        threshold: Confidence threshold
        truncate_chars: Optional text truncation limit
    
    Returns:
        Dict with entities, latency_ms, was_truncated
    """
    # Truncate if needed
    was_truncated = False
    if truncate_chars and len(text) > truncate_chars:
        text = text[:truncate_chars] + "..."
        was_truncated = True
        logger.warning(f"Text truncated to {truncate_chars} chars")
    
    # Infer entity labels from schema if not provided
    if entity_labels is None:
        entity_labels = _infer_labels_from_schema(entity_schema)
        logger.info(f"Inferred GLiNER labels from schema: {entity_labels}")
    
    # Extract with GLiNER
    gliner_entities, latency_ms = gliner_model.extract_entities(
        text, entity_labels, threshold=threshold
    )
    
    # Map to schema
    mapped_entities = gliner_model.map_to_schema(
        gliner_entities, entity_schema, label_to_type_map
    )
    
    logger.info(f"GLiNER: extracted {len(gliner_entities)} raw, mapped {len(mapped_entities)} to schema")
    
    return {
        "entities": mapped_entities,
        "latency_ms": latency_ms,
        "was_truncated": was_truncated,
        "raw_gliner_count": len(gliner_entities)
    }


def _infer_labels_from_schema(entity_schema: Dict) -> List[str]:
    """Infer GLiNER labels from entity schema (DocRED format)"""
    labels = set()
    
    # Get entity types from schema
    entity_types = entity_schema.get("entity_types", [])
    
    # Map DocRED types to GLiNER labels
    if "PER" in entity_types:
        labels.update(["person", "people"])
    if "ORG" in entity_types:
        labels.update(["organization", "company", "org"])
    if "LOC" in entity_types:
        labels.update(["location", "place", "loc"])
    if "TIME" in entity_types:
        labels.update(["time", "date"])
    if "NUM" in entity_types:
        labels.update(["number", "num"])
    if "MISC" in entity_types:
        labels.update(["misc", "miscellaneous"])
    
    return sorted(list(labels))


def extract_gliner_only(
    client: GLiNERExtractor,
    text: str,
    entity_schema: Dict,
    entity_labels: Optional[List[str]] = None,
    label_to_type_map: Optional[Dict[str, str]] = None,
    threshold: float = 0.5,
    truncate_chars: int = 1000000
) -> Dict:
    """
    GLiNER-only extraction (no LLM relations step).
    
    This is for testing GLiNER entity extraction without the LLM relation extraction.
    
    Returns:
        Dict with entities, triples (empty), tokens_used, latency_ms, was_truncated
    """
    result = extract_with_gliner(
        text=text,
        entity_schema=entity_schema,
        gliner_model=client,
        entity_labels=entity_labels,
        label_to_type_map=label_to_type_map,
        threshold=threshold,
        truncate_chars=truncate_chars
    )
    
    return {
        "entities": result["entities"],
        "triples": [],  # No relations extracted
        "new_relations_proposed": [],
        "tokens_used": 0,  # GLiNER doesn't use tokens
        "latency_ms": result["latency_ms"],
        "was_truncated": result["was_truncated"],
        "raw_gliner_count": result["raw_gliner_count"]
    }


def extract_hybrid_gliner_llm(
    gliner_client: GLiNERExtractor,
    llm_client,  # OutlinesModelClient
    text: str,
    entity_schema: Dict,
    relation_prompt: Dict,
    llm_model: str,
    temperature: float,
    entity_labels: Optional[List[str]] = None,
    label_to_type_map: Optional[Dict[str, str]] = None,
    gliner_threshold: float = 0.5,
    truncate_chars: int = 1000000,
    top_p: float = 1.0,
    seed: Optional[int] = None,
    max_tokens: Optional[int] = None,
    constrain_relations: bool = False,
) -> Dict:
    """
    Hybrid extraction: GLiNER for entities + LLM for relations.

    Relation extraction is delegated to ``extract_relations_llm`` so that
    constrained-decoding, schema validation, and new-relation discovery
    behave identically to the LLM-only two-step path.
    """
    from .llm_extractor import extract_relations_llm

    # Step 1: Extract entities with GLiNER
    logger.debug("Step 1: Extracting entities with GLiNER")

    gliner_result = extract_with_gliner(
        text=text,
        entity_schema=entity_schema,
        gliner_model=gliner_client,
        entity_labels=entity_labels,
        label_to_type_map=label_to_type_map,
        threshold=gliner_threshold,
        truncate_chars=truncate_chars,
    )

    entities = gliner_result["entities"]
    gliner_latency = gliner_result["latency_ms"]

    logger.info(f"GLiNER extracted {len(entities)} entities in {gliner_latency}ms")

    # Early exit if no entities found
    if not entities:
        logger.info("No entities found, skipping relation extraction")
        return {
            "entities": [],
            "triples": [],
            "new_relations_proposed": [],
            "tokens_used": 0,
            "latency_ms": gliner_latency,
            "gliner_latency_ms": gliner_latency,
            "llm_latency_ms": 0,
            "was_truncated": gliner_result["was_truncated"],
            "raw_gliner_count": gliner_result["raw_gliner_count"],
        }

    # Build entity type map for validation (same shape as the LLM-only path)
    entity_type_map = {entity["name"].lower(): entity["type"] for entity in entities}

    # Step 2: Extract relations with LLM (delegated for behavioural parity)
    logger.debug("Step 2: Extracting relations with LLM")
    triples, new_relations, llm_tokens, llm_latency = extract_relations_llm(
        client=llm_client,
        text=text,
        entities=entities,
        entity_type_map=entity_type_map,
        relation_prompt=relation_prompt,
        model=llm_model,
        temperature=temperature,
        top_p=top_p,
        seed=seed,
        max_tokens=max_tokens,
        constrain_relations=constrain_relations,
    )

    return {
        "entities": entities,
        "triples": triples,
        "new_relations_proposed": new_relations,
        "tokens_used": llm_tokens,
        "latency_ms": gliner_latency + llm_latency,
        "gliner_latency_ms": gliner_latency,
        "llm_latency_ms": llm_latency,
        "was_truncated": gliner_result["was_truncated"],
        "raw_gliner_count": gliner_result["raw_gliner_count"],
    }