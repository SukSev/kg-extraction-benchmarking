"""Extraction router - selects and executes appropriate extraction strategy"""
import logging
from typing import Dict, Optional, TYPE_CHECKING

from .client import OutlinesModelClient
from .cache import CacheManager, build_cache_key

if TYPE_CHECKING:
    from .gliner_extractor import GLiNERExtractor

logger = logging.getLogger(__name__)


def extract_with_cache(
    client: OutlinesModelClient,
    text: str,
    model: str,
    temperature: float,
    truncate_chars: int,
    prompts: Dict,
    cache_manager: CacheManager,
    prompt_hash: str,
    seed: Optional[int],
    iteration: int,
    total_iterations: int,
    two_step: bool = True,
    top_p: float = 1.0,
    fresh_iterations: bool = False,
    bypass_cache: bool = False,
    gliner_client: Optional["GLiNERExtractor"] = None,
    gliner_config: Optional[Dict] = None,
    max_tokens: Optional[int] = None,
    constrain_relations: bool = False
) -> Dict:
    """
    Route extraction request to appropriate extractor with caching.
    
    Supports extraction modes:
    1. LLM-only: Single-step or two-step LLM extraction (based on two_step config)
    2. GLiNER-only: GLiNER entities only (no relations)
    3. Hybrid: GLiNER entities + LLM relations
    
    Returns extraction results with cache_status field.
    """
    # Determine extraction mode
    use_gliner = gliner_client is not None and gliner_config is not None
    if use_gliner:
        mode = gliner_config.get("mode", "hybrid")
    elif two_step:
        mode = "llm_two_step"
    else:
        mode = "llm_single_step"

    # Cache key construction lives in cache.build_cache_key; passing the
    # GLiNER mode/threshold only when GLiNER is active keeps the suffix
    # absent for pure-LLM runs.
    cache_key = build_cache_key(
        text=text,
        model=model,
        prompt_hash=prompt_hash,
        temperature=temperature,
        truncate_chars=truncate_chars,
        seed=seed,
        two_step=two_step,
        top_p=top_p,
        constrain_relations=constrain_relations,
        max_tokens=max_tokens,
        gliner_mode=mode if use_gliner else None,
        gliner_threshold=gliner_config.get("threshold", 0.5) if use_gliner else None,
    )
    
    # Determine cache behavior
    should_read_cache = True
    should_write_cache = True
    
    if bypass_cache:
        should_read_cache = False
        should_write_cache = False
    elif fresh_iterations and iteration > 1:
        should_read_cache = False
        should_write_cache = False
    elif total_iterations > 1 and iteration > 1:
        should_read_cache = True
        should_write_cache = False
    
    # Try cache
    if should_read_cache:
        cached = cache_manager.get(cache_key)
        if cached:
            logger.debug(f"Cache hit for mode: {mode}")
            return {
                "triples": cached["triples"],
                "entities": cached.get("entities"),
                "new_relations_proposed": cached.get("new_relations_proposed", []),
                "tokens_used": cached["tokens_used"],
                "latency_ms": cached["latency_ms"],
                "was_truncated": cached["was_truncated"],
                "cache_status": "hit",
                "extraction_mode": mode
            }
    
    # Perform extraction based on mode
    logger.debug(f"Cache miss, performing extraction with mode: {mode}")
    
    if mode == "gliner_only":
        result = _extract_gliner_only(
            gliner_client, text, prompts, gliner_config, truncate_chars
        )
    elif mode == "hybrid":
        result = _extract_hybrid(
            gliner_client, client, text, model, temperature,
            prompts, gliner_config, truncate_chars, top_p=top_p, seed=seed,
            max_tokens=max_tokens, constrain_relations=constrain_relations,
        )
    elif mode == "llm_single_step":
        result = _extract_single_step(
            client, text, model, temperature, prompts, truncate_chars,
            top_p=top_p, seed=seed, max_tokens=max_tokens,
            constrain_relations=constrain_relations
        )
    else:  # llm_two_step
        result = _extract_llm_two_step(
            client, text, model, temperature, prompts, truncate_chars,
            top_p=top_p, seed=seed, max_tokens=max_tokens,
            constrain_relations=constrain_relations
        )
    
    # Add extraction mode to result
    result["extraction_mode"] = mode
    
    # Write to cache
    if should_write_cache:
        cache_data = {
            "entities": result.get("entities"),
            "triples": result["triples"],
            "new_relations_proposed": result.get("new_relations_proposed", []),
            "tokens_used": result["tokens_used"],
            "latency_ms": result["latency_ms"],
            "was_truncated": result["was_truncated"]
        }
        cache_manager.set(cache_key, cache_data)
    
    result["cache_status"] = "miss" if should_read_cache else "bypassed"
    return result


def _extract_llm_two_step(
    client: OutlinesModelClient,
    text: str,
    model: str,
    temperature: float,
    prompts: Dict,
    truncate_chars: int,
    top_p: float = 1.0,
    seed: Optional[int] = None,
    max_tokens: Optional[int] = None,
    constrain_relations: bool = False
) -> Dict:
    """Extract using LLM in two steps: entities then relations"""
    from .llm_extractor import extract_two_step_llm

    logger.info("Using LLM two-step extraction (entities → relations)")

    return extract_two_step_llm(
        client=client,
        text=text,
        entity_prompt=prompts["entities"],
        relation_prompt=prompts["relations"],
        model=model,
        temperature=temperature,
        truncate_chars=truncate_chars,
        top_p=top_p,
        seed=seed,
        max_tokens=max_tokens,
        constrain_relations=constrain_relations
    )


def _extract_single_step(
    client: OutlinesModelClient,
    text: str,
    model: str,
    temperature: float,
    prompts: Dict,
    truncate_chars: int,
    top_p: float = 1.0,
    seed: Optional[int] = None,
    max_tokens: Optional[int] = None,
    constrain_relations: bool = False
) -> Dict:
    """Extract using LLM in single step: triples directly from text"""
    from .llm_extractor import extract_single_step_llm

    logger.info("Using LLM single-step extraction (direct triple extraction)")

    return extract_single_step_llm(
        client=client,
        text=text,
        general_prompt=prompts["general"],
        model=model,
        temperature=temperature,
        truncate_chars=truncate_chars,
        top_p=top_p,
        seed=seed,
        max_tokens=max_tokens,
        constrain_relations=constrain_relations
    )


def _extract_gliner_only(
    gliner_client: "GLiNERExtractor",
    text: str,
    prompts: Dict,
    gliner_config: Dict,
    truncate_chars: int
) -> Dict:
    """Extract using GLiNER only (no relations)"""
    try:
        from .gliner_extractor import extract_gliner_only
    except ImportError:
        logger.error("GLiNER requested but not installed")
        raise ImportError("Install gliner: pip install gliner")
    
    logger.info("Using GLiNER-only extraction")
    
    entity_schema = prompts.get("entity_schema")
    
    return extract_gliner_only(
        client=gliner_client,
        text=text,
        entity_schema=entity_schema,
            entity_labels=gliner_config.get("entity_labels"),
            label_to_type_map=gliner_config.get("label_to_type_map"),
        threshold=gliner_config.get("threshold", 0.5),
        truncate_chars=truncate_chars
    )


def _extract_hybrid(
    gliner_client: "GLiNERExtractor",
    llm_client: OutlinesModelClient,
    text: str,
    model: str,
    temperature: float,
    prompts: Dict,
    gliner_config: Dict,
    truncate_chars: int,
    top_p: float = 1.0,
    seed: Optional[int] = None,
    max_tokens: Optional[int] = None,
    constrain_relations: bool = False,
) -> Dict:
    """Extract using GLiNER for entities + LLM for relations"""
    try:
        from .gliner_extractor import extract_hybrid_gliner_llm
    except ImportError:
        logger.error("GLiNER requested but not installed")
        raise ImportError("Install gliner: pip install gliner")

    logger.info("Using hybrid extraction (GLiNER entities + LLM relations)")

    entity_schema = prompts.get("entity_schema")

    return extract_hybrid_gliner_llm(
        gliner_client=gliner_client,
        llm_client=llm_client,
        text=text,
        entity_schema=entity_schema,
        relation_prompt=prompts["relations"],
        llm_model=model,
        temperature=temperature,
        entity_labels=gliner_config.get("entity_labels"),
        label_to_type_map=gliner_config.get("label_to_type_map"),
        gliner_threshold=gliner_config.get("threshold", 0.5),
        truncate_chars=truncate_chars,
        top_p=top_p,
        seed=seed,
        max_tokens=max_tokens,
        constrain_relations=constrain_relations,
    )