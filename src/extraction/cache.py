"""Cache management for extraction results"""
import hashlib
import json
import logging
from pathlib import Path
from typing import Dict, Optional

logger = logging.getLogger(__name__)


def build_cache_key(
    text: str,
    model: str,
    prompt_hash: str,
    temperature: float,
    truncate_chars: int,
    seed: Optional[int],
    two_step: bool,
    top_p: float,
    constrain_relations: bool,
    max_tokens: Optional[int] = None,
    gliner_mode: Optional[str] = None,
    gliner_threshold: Optional[float] = None,
) -> str:
    """Build a deterministic SHA256 cache key for an extraction call.

    Every input that can change the model output participates in the key.
    Adding a new input is the right thing to do whenever a code change can
    cause the same (text, model) pair to produce different outputs.
    """
    suffix = ""
    if gliner_mode is not None:
        threshold = gliner_threshold if gliner_threshold is not None else 0.5
        suffix = f"_gliner_{gliner_mode}_{threshold}"

    parts = [
        text,
        model,
        prompt_hash + suffix,
        str(temperature),
        str(truncate_chars),
        str(seed) if seed is not None else "none",
        str(two_step),
        str(top_p),
        str(constrain_relations),
        str(max_tokens) if max_tokens is not None else "none",
    ]
    return hashlib.sha256("||".join(parts).encode()).hexdigest()


class CacheManager:
    """Manages cache with JSON serialization"""
    
    def __init__(self, cache_path: str, save_every: int = 10):
        self.cache_path = Path(cache_path)
        self.save_every = save_every
        self.dirty_count = 0
        self.cache = self._load()
        logger.info(f"Loaded cache from {cache_path} ({len(self.cache)} entries)")
    
    def _load(self) -> Dict:
        """Load cache from disk"""
        if not self.cache_path.exists():
            logger.info(f"Cache file not found, starting with empty cache")
            return {}
        
        try:
            with open(self.cache_path, "r", encoding="utf-8") as f:
                cache = json.load(f)
                if not isinstance(cache, dict):
                    raise ValueError("Cache must be a dict")
                return cache
        except Exception as e:
            logger.warning(f"Cache corrupted, starting fresh: {e}")
            return {}
    
    def _save(self) -> None:
        """Save cache atomically"""
        temp_path = self.cache_path.with_suffix('.json.tmp')
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            with open(temp_path, "w", encoding="utf-8") as f:
                json.dump(self.cache, f, ensure_ascii=False, indent=2)
            temp_path.replace(self.cache_path)
            self.dirty_count = 0
            logger.debug(f"Saved cache to {self.cache_path}")
        except Exception as e:
            logger.error(f"Failed to save cache: {e}")
            if temp_path.exists():
                temp_path.unlink()
    
    def get(self, key: str) -> Optional[Dict]:
        """Get cached value"""
        return self.cache.get(key)
    
    def set(self, key: str, value: Dict) -> None:
        """Set cached value"""
        self.cache[key] = value
        self.dirty_count += 1
        if self.dirty_count >= self.save_every:
            self._save()
    
    def flush(self) -> None:
        """Force save cache"""
        if self.dirty_count > 0:
            self._save()
            logger.info(f"Flushed cache ({len(self.cache)} entries)")
    
    def __len__(self) -> int:
        return len(self.cache)