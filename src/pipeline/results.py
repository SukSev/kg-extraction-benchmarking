"""Results writing and run management"""
import json
import logging
import re
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import yaml

logger = logging.getLogger(__name__)


def sanitize_model_name(model: str) -> str:
    """Convert model name to safe filename component"""
    safe = model.replace('/', '_').replace('\\', '_').replace(':', '_')
    safe = re.sub(r'[*?"<>|]', '_', safe)
    safe = safe.strip()
    if len(safe) > 200:
        safe = safe[:200]
    return safe or "unknown_model"


class ResultsWriter:
    """Handles JSONL result writing"""
    
    def __init__(self, run_dir: Path, model: str, iteration: int):
        safe_model = sanitize_model_name(model)
        filename = f"results_{safe_model}_iter{iteration}.jsonl"
        self.filepath = run_dir / filename
        self.file = None
        self._open()
    
    def _open(self):
        """Open file for writing"""
        try:
            self.file = open(self.filepath, "w", encoding="utf-8")
            logger.debug(f"Opened results file: {self.filepath}")
        except IOError as e:
            raise IOError(f"Failed to open results file {self.filepath}: {e}")
    
    def write(self, result: Dict):
        """Write single result with error handling"""
        try:
            json.dump(result, self.file, ensure_ascii=False)
            self.file.write("\n")
            self.file.flush()
        except IOError as e:
            raise IOError(f"Failed to write to {self.filepath}: {e}")
    
    def close(self):
        """Close file safely"""
        if self.file and not self.file.closed:
            try:
                self.file.flush()
                self.file.close()
                logger.debug(f"Closed results file: {self.filepath}")
            except Exception as e:
                logger.error(f"Error closing {self.filepath}: {e}")
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False


def setup_run(results_dir: str, df, models: List[str], iterations: int, config) -> Tuple[Path, Dict]:
    """Setup run directory and summary"""
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = Path(results_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info(f"Run directory: {run_dir}")
    
    # Save config
    config_dict = config.model_dump() if hasattr(config, 'model_dump') else config
    config_dict["run_id"] = run_id
    with open(run_dir / "config.yaml", "w") as f:
        yaml.dump(config_dict, f, default_flow_style=False)
    
    # Initialize summary
    summary = {
        "run_id": run_id,
        "start_time": datetime.now().isoformat(),
        "total_documents": len(df),
        "total_iterations": iterations,
        "models": {},
        "errors": []
    }
    
    # Initialize per-model stats
    for model in models:
        summary["models"][model] = {
            "iterations": {i: {
                "documents_processed": 0,
                "documents_failed": 0,
                "total_triples": 0,
                "total_entities": 0,
                "total_tokens": 0,
                "total_latency_ms": 0,
                "cache_hits": 0,
                "cache_misses": 0,
                "cache_bypassed": 0,
                "truncation_count": 0,
                "new_relations_count": 0
            } for i in range(1, iterations + 1)}
        }
    
    return run_dir, summary


def update_summary(summary: Dict, model: str, iteration: int, result: Dict):
    """Update summary statistics from result"""
    # Check if this is an error result
    if result.get("error"):
        summary["errors"].append({
            "model": model,
            "iteration": iteration,
            "doc_id": result.get("doc_id"),
            "doc_index": result.get("doc_index"),
            "error_type": result.get("error_type"),
            "error_message": result.get("error_message"),
            "timestamp": datetime.now().isoformat()
        })
        summary["models"][model]["iterations"][iteration]["documents_failed"] += 1
        return
    
    # Normal result processing
    stats = summary["models"][model]["iterations"][iteration]
    stats["documents_processed"] += 1
    stats["total_triples"] += result["num_triples"]
    stats["total_tokens"] += result["tokens_used"]
    stats["total_latency_ms"] += result["latency_ms"]
    
    if result.get("num_entities") is not None:
        stats["total_entities"] += result["num_entities"]
    
    # Track new relations
    if result.get("new_relations_proposed"):
        stats["new_relations_count"] += len(result["new_relations_proposed"])
    
    # Track cache behavior
    if result["cache_status"] == "hit":
        stats["cache_hits"] += 1
    elif result["cache_status"] == "bypassed":
        stats["cache_bypassed"] += 1
    else:  # miss
        stats["cache_misses"] += 1
    
    if result["was_truncated"]:
        stats["truncation_count"] += 1


def finalize_run(run_dir: Path, summary: Dict, cache_manager):
    """Compute final statistics and save summary"""
    summary["end_time"] = datetime.now().isoformat()
    summary["cache_entries"] = len(cache_manager)
    summary["total_errors"] = len(summary["errors"])
    
    # Compute averages per iteration
    for model_name, model_data in summary["models"].items():
        for iter_num, stats in model_data["iterations"].items():
            n = stats["documents_processed"]
            if n > 0:
                stats["avg_triples_per_doc"] = stats["total_triples"] / n
                stats["avg_entities_per_doc"] = stats["total_entities"] / n
                stats["avg_tokens_per_doc"] = stats["total_tokens"] / n
                stats["avg_latency_ms"] = stats["total_latency_ms"] / n
    
    # Save summary
    with open(run_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    
    # Save errors separately if any
    if summary["errors"]:
        with open(run_dir / "errors.jsonl", "w") as f:
            for error in summary["errors"]:
                json.dump(error, f)
                f.write("\n")
    
    # Print report
    logger.info("="*60)
    logger.info(f"Run {summary['run_id']} complete")
    logger.info(f"Documents: {summary['total_documents']}")
    logger.info(f"Iterations: {summary['total_iterations']}")
    
    if summary["total_errors"] > 0:
        logger.warning(f"⚠ Errors: {summary['total_errors']} (see errors.jsonl)")
    
    logger.info(f"Results: {run_dir}/")
    
    for model_name, model_data in summary["models"].items():
        logger.info(f"\n{model_name}:")
        for iter_num, stats in model_data["iterations"].items():
            logger.info(f"  Iteration {iter_num}:")
            logger.info(f"    Processed: {stats['documents_processed']}")
            if stats['documents_failed'] > 0:
                logger.info(f"    Failed: {stats['documents_failed']}")
            logger.info(
                f"    Triples: {stats['total_triples']} "
                f"(avg: {stats.get('avg_triples_per_doc', 0):.1f}/doc)"
            )
            logger.info(
                f"    Entities: {stats['total_entities']} "
                f"(avg: {stats.get('avg_entities_per_doc', 0):.1f}/doc)"
            )
            logger.info(
                f"    Tokens: {stats['total_tokens']:,} "
                f"(avg: {stats.get('avg_tokens_per_doc', 0):.0f}/doc)"
            )
            
            # Show cache stats
            cache_bypassed = stats.get("cache_bypassed", 0)
            if cache_bypassed > 0:
                logger.info(f"    Cache: bypassed ({cache_bypassed} documents)")
            else:
                total_cache_ops = stats['cache_hits'] + stats['cache_misses']
                if total_cache_ops > 0:
                    hit_rate = stats['cache_hits'] / total_cache_ops * 100
                    logger.info(
                        f"    Cache: {stats['cache_hits']} hits, {stats['cache_misses']} misses "
                        f"({hit_rate:.1f}% hit rate)"
                    )
            
            if stats['truncation_count'] > 0:
                logger.info(f"    Truncated: {stats['truncation_count']} docs")
            
            if stats['new_relations_count'] > 0:
                logger.info(f"    New relations proposed: {stats['new_relations_count']}")
    
    logger.info(f"\nCache: {len(cache_manager)} entries")
    logger.info("="*60)