# src/extraction/__init__.py
"""Extraction components"""

from .client import OutlinesModelClient
from .cache import CacheManager, build_cache_key
from .router import extract_with_cache
from .llm_extractor import extract_two_step_llm, extract_entities_llm, extract_relations_llm

# GLiNER is optional
try:
    from .gliner_extractor import (
        GLiNERExtractor,
        extract_with_gliner,
        extract_gliner_only,
        extract_hybrid_gliner_llm
    )
    __all__ = [
        "OutlinesModelClient",
        "CacheManager",
        "build_cache_key",
        "extract_with_cache",
        "extract_two_step_llm",
        "extract_entities_llm",
        "extract_relations_llm",
        "GLiNERExtractor",
        "extract_with_gliner",
        "extract_gliner_only",
        "extract_hybrid_gliner_llm",
    ]
except ImportError:
    __all__ = [
        "OutlinesModelClient",
        "CacheManager",
        "build_cache_key",
        "extract_with_cache",
        "extract_two_step_llm",
        "extract_entities_llm",
        "extract_relations_llm",
    ]
