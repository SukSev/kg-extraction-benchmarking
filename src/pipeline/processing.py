"""Document processing pipeline"""
import logging
from datetime import datetime
from typing import Dict, Optional, TYPE_CHECKING

from ..extraction.router import extract_with_cache
from ..extraction.client import OutlinesModelClient
from ..extraction.cache import CacheManager

# Import GLiNER only for type checking (optional dependency)
if TYPE_CHECKING:
    from ..extraction.gliner_extractor import GLiNERExtractor

logger = logging.getLogger(__name__)


def process_document(
    row: Dict, 
    doc_idx: int, 
    model: str, 
    iteration: int,
    client: OutlinesModelClient, 
    cache_manager: CacheManager,
    config,
    prompts: Dict,
    total_iterations: int,
    fresh_iterations: bool = False,
    bypass_cache: bool = False,
    gliner_client: Optional["GLiNERExtractor"] = None
) -> Optional[Dict]:
    """
    Process single document with error handling.
    Supports both LLM-only and GLiNER-based extraction.
    
    Returns dict with extraction results or error info.
    """
    try:
        text = row.get("text", "")
        if not text:
            logger.warning(f"Document {doc_idx} has empty text, skipping")
            return None
        
        # Prepare GLiNER config if enabled
        gliner_config = None
        if gliner_client is not None and config.gliner and config.gliner.enabled:
            gliner_config = {
                "mode": config.gliner.mode,
                "threshold": config.gliner.threshold,
                "entity_labels": config.gliner.entity_labels,
                "label_to_type_map": config.gliner.label_to_type_map
            }
        
        if config.defaults.two_step:
            prompt_hash = prompts["combined_hash"]
        else:
            prompt_hash = prompts["general"]["hash"]

        
        # Extract with caching
        result = extract_with_cache(
            client=client,
            text=text,
            model=model,
            temperature=config.defaults.temperature,
            truncate_chars=config.defaults.truncate_chars,
            prompts=prompts,
            cache_manager=cache_manager,
            prompt_hash=prompt_hash,
            seed=config.defaults.seed,
            iteration=iteration,
            total_iterations=total_iterations,
            two_step=config.defaults.two_step,
            top_p=config.defaults.top_p,
            fresh_iterations=fresh_iterations,
            bypass_cache=bypass_cache,
            gliner_client=gliner_client,
            gliner_config=gliner_config,
            max_tokens=config.defaults.max_tokens,
            constrain_relations=config.defaults.constrain_relations
        )
        
        # Build output record
        return {
            "doc_id": row.get("id"),
            "doc_index": doc_idx,
            "source_link": row.get("link"),
            "source_text_preview": text,
            "model": model,
            "iteration": iteration,
            "prompt_hash": prompt_hash,
            "temperature": config.defaults.temperature,
            "top_p": config.defaults.top_p,
            "seed": config.defaults.seed,
            "two_step": config.defaults.two_step,
            "extraction_mode": result.get("extraction_mode", "unknown"),
            "entities": result.get("entities"),
            "triples": result["triples"],
            "new_relations_proposed": result.get("new_relations_proposed", []),
            "num_entities": len(result["entities"]) if result.get("entities") else None,
            "num_triples": len(result["triples"]),
            "tokens_used": result["tokens_used"],
            "latency_ms": result["latency_ms"],
            "cache_status": result["cache_status"],
            "was_truncated": result["was_truncated"],
            "timestamp": datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(
            f"ERROR processing doc {doc_idx} (id: {row.get('id', 'unknown')}): "
            f"{type(e).__name__}: {e}",
            exc_info=True
        )
        
        # Return error info for tracking
        return {
            "error": True,
            "doc_id": row.get("id"),
            "doc_index": doc_idx,
            "error_type": type(e).__name__,
            "error_message": str(e)
        }