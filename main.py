"""
Knowledge Graph Extraction Pipeline
Main entry point for the extraction system.
"""
import argparse
import logging
import sys
from tqdm import tqdm

from src.models.config import Config
from src.schema.entity_schema import EntitySchemaLoader
from src.schema.relation_schema import RelationSchemaLoader
from src.schema.prompts import PromptLoader
from src.extraction.client import OutlinesModelClient
from src.extraction.cache import CacheManager
from src.pipeline.dataset import DatasetLoader
from src.pipeline.processing import process_document
from src.pipeline.results import ResultsWriter, setup_run, update_summary, finalize_run


def setup_logging(verbose: bool = False):
    """Configure logging"""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )


def main():
    # Parse arguments
    parser = argparse.ArgumentParser(description="KG extraction pipeline with Outlines")
    parser.add_argument("--config", default="config.yaml", help="Path to config file")
    parser.add_argument(
        "--iterations", type=int, default=1, 
        help="Number of iterations per document (default: 1)"
    )
    parser.add_argument(
        "--fresh-each-iteration", action="store_true",
        help="Force fresh API calls for iterations 2+ (for non-determinism testing)"
    )
    parser.add_argument(
        "--bypass-cache", action="store_true",
        help="Ignore all cache (never read, never write)"
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true",
        help="Enable verbose logging"
    )
    args = parser.parse_args()
    
    # Setup logging
    setup_logging(args.verbose)
    logger = logging.getLogger(__name__)
    
    # Load configuration
    logger.info(f"Loading configuration from {args.config}")
    try:
        config = Config.from_yaml(args.config)
    except FileNotFoundError:
        logger.error(f"Config file not found: {args.config}")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Configuration error: {e}")
        sys.exit(1)
    
    logger.info(f"Models: {', '.join(config.models)}")
    
    # Initialize Outlines client
    try:
        client = OutlinesModelClient(
            config.api.base_url,
            config.api.api_key_env,
            seed=config.defaults.seed,
            max_retries=config.defaults.max_retries,
            reasoning_effort=config.defaults.reasoning_effort,
            request_timeout_s=config.defaults.request_timeout_s,
        )
        logger.info("Initialized Outlines client with structured generation")
    except RuntimeError as e:
        logger.error(f"Client initialization error: {e}")
        sys.exit(1)
    
    # Initialize GLiNER if enabled
    gliner_client = None
    if config.gliner and config.gliner.enabled:
        try:
            from src.extraction.gliner_extractor import GLiNERExtractor
            gliner_client = GLiNERExtractor(
                model_name=config.gliner.model_name,
                device=config.gliner.device
            )
            logger.info(f"Initialized GLiNER: {config.gliner.model_name}")
            logger.info(f"  Mode: {config.gliner.mode}")
            logger.info(f"  Threshold: {config.gliner.threshold}")
        except ImportError:
            logger.error("GLiNER requested but 'gliner' package not installed. Install with: pip install gliner")
            sys.exit(1)
        except Exception as e:
            logger.error(f"GLiNER initialization error: {e}")
            sys.exit(1)
    
    # Initialize cache
    cache_manager = CacheManager(
        config.defaults.cache_path,
        save_every=config.defaults.cache_save_every
    )
    
    # Load schemas
    logger.info("\nLoading schemas...")
    try:
        entity_schema = EntitySchemaLoader.load(config.entity_schema)
        relation_schema = RelationSchemaLoader.load(config.relation_schema)
    except Exception as e:
        logger.error(f"Schema loading error: {e}")
        sys.exit(1)
    
    # Load prompts
    logger.info("\nLoading prompts...")
    try:
        prompts = PromptLoader.load_all_prompts(
            config.prompts.general,
            config.prompts.entities,
            config.prompts.relations,
            entity_schema,
            relation_schema
        )
    except Exception as e:
        logger.error(f"Prompt loading error: {e}")
        sys.exit(1)
    
    # Load dataset
    logger.info("\nLoading dataset...")
    try:
        df = DatasetLoader.load(config.dataset)
    except Exception as e:
        logger.error(f"Dataset loading error: {e}")
        sys.exit(1)
    
    if df.empty:
        logger.warning("No data to process. Exiting.")
        sys.exit(0)
    
    # Setup run
    run_dir, summary = setup_run(
        config.defaults.results_dir, 
        df, 
        config.models, 
        args.iterations,
        config
    )
    
    # Show extraction mode info
    logger.info("\n" + "="*60)
    logger.info("EXTRACTION MODE")
    logger.info("="*60)
    
    if config.gliner and config.gliner.enabled:
        logger.info(f"Entity Extraction: GLiNER ({config.gliner.model_name})")
        if config.gliner.mode == "gliner_only":
            logger.info("Relation Extraction: None (GLiNER-only mode)")
        else:
            logger.info(f"Relation Extraction: LLM (hybrid mode)")
    else:
        if config.defaults.two_step:
            logger.info("Extraction: Two-step (Entities → Relations)")
        else:
            logger.info("Extraction: Single-step (Direct triple extraction)")
    
    logger.info(f"Inference settings: temp={config.defaults.temperature}, top_p={config.defaults.top_p}, seed={config.defaults.seed}")
    if config.defaults.constrain_relations:
        logger.info("Schema enforcement: relation predicates Enum-constrained during generation")
    else:
        logger.info("Schema enforcement: relation predicates validated post-hoc only")
    logger.info(f"Text truncation: {config.defaults.truncate_chars} chars")
    
    if args.bypass_cache:
        logger.info("\nℹ Cache bypass enabled:")
        logger.info("  - All iterations: Never read cache, never write cache")
        logger.info("  - All results logged normally")
    elif args.fresh_each_iteration and args.iterations > 1:
        logger.info(f"\nℹ Fresh iterations mode ({args.iterations} iterations):")
        logger.info(f"  - Iteration 1: Read cache if available, write to cache on miss")
        logger.info(f"  - Iterations 2-{args.iterations}: Fresh API calls (cache ignored, not written)")
        logger.info(f"  - Purpose: Test model non-determinism")
    elif args.iterations > 1:
        logger.info(f"\nℹ Multiple iterations ({args.iterations}):")
        logger.info(f"  - Iteration 1: Read cache if available, write to cache on miss")
        logger.info(f"  - Iterations 2-{args.iterations}: Read cache from iter 1, never write")
        logger.info(f"  - Purpose: Cost optimization, verify cache consistency")
    else:
        logger.info("\nℹ Single iteration: Normal caching (read and write)")
    
    logger.info("="*60 + "\n")
    
    # Process each model
    try:
        for model_idx, model in enumerate(config.models, 1):
            logger.info(f"\n{'='*60}")
            logger.info(f"Model {model_idx}/{len(config.models)}: {model}")
            logger.info(f"{'='*60}")
            
            # Process each iteration
            for iteration in range(1, args.iterations + 1):
                if args.iterations > 1:
                    iter_mode = ""
                    if args.bypass_cache:
                        iter_mode = " (BYPASS)"
                    elif args.fresh_each_iteration and iteration > 1:
                        iter_mode = " (FRESH)"
                    logger.info(f"\n--- Iteration {iteration}/{args.iterations}{iter_mode} ---")
                
                # Track stats for progress bar
                cache_hits = 0
                cache_misses = 0
                cache_bypassed = 0
                total_entities = 0
                total_triples = 0
                
                # Open results writer
                try:
                    with ResultsWriter(run_dir, model, iteration) as writer:
                        # Process documents
                        desc = f"{model[:30]} i{iteration}" if args.iterations > 1 else model[:40]
                        progress = tqdm(df.itertuples(), total=len(df), desc=desc)
                        
                        for row_tuple in progress:
                            row_dict = {
                                "id": row_tuple.id,
                                "text": row_tuple.text,
                            }
                            if hasattr(row_tuple, "link"):
                                row_dict["link"] = row_tuple.link
                            
                            doc_idx = row_tuple.Index
                            
                            # Process document
                            result = process_document(
                                row_dict, doc_idx, model, iteration,
                                client, cache_manager, config, prompts,
                                total_iterations=args.iterations,
                                fresh_iterations=args.fresh_each_iteration,
                                bypass_cache=args.bypass_cache,
                                gliner_client=gliner_client
                            )
                            
                            if result:
                                # Write result
                                if not result.get("error"):
                                    writer.write(result)
                                    
                                    # Track stats
                                    total_triples += result.get("num_triples", 0)
                                    if result.get("num_entities") is not None:
                                        total_entities += result["num_entities"]
                                
                                # Update summary
                                update_summary(summary, model, iteration, result)
                                
                                # Track cache stats
                                if not result.get("error"):
                                    if result["cache_status"] == "hit":
                                        cache_hits += 1
                                    elif result["cache_status"] == "bypassed":
                                        cache_bypassed += 1
                                    else:
                                        cache_misses += 1
                                    
                                    # Update progress bar
                                    total_ops = cache_hits + cache_misses + cache_bypassed
                                    postfix = {}
                                    
                                    if total_ops > 0:
                                        if cache_bypassed > 0:
                                            postfix['cache'] = '0%'
                                            postfix['bypass'] = cache_bypassed
                                        else:
                                            hit_rate = cache_hits / (cache_hits + cache_misses) * 100
                                            postfix['cache'] = f'{hit_rate:.0f}%'
                                    
                                    postfix['T'] = total_triples
                                    postfix['E'] = total_entities
                                    
                                    progress.set_postfix(postfix)
                        
                        # Iteration summary
                        logger.info(f"\n  Iteration {iteration} complete:")
                        logger.info(f"    Triples: {total_triples}")
                        logger.info(f"    Entities: {total_entities}")
                
                except IOError as e:
                    logger.error(f"\nFatal I/O error: {e}")
                    logger.error("Stopping processing to prevent data loss")
                    break
            
            # Flush cache after each model
            logger.info("Flushing cache...")
            cache_manager.flush()
    
    except KeyboardInterrupt:
        logger.warning("\n\n Interrupted by user. Saving progress...")
    
    except Exception as e:
        logger.error(f"\n\n Fatal error: {e}", exc_info=True)
    
    finally:
        # Final cache flush
        logger.info("Saving cache...")
        cache_manager.flush()
        
        # Finalize and save summary
        finalize_run(run_dir, summary, cache_manager)
        
        logger.info("\n Pipeline complete!")


if __name__ == "__main__":
    main()