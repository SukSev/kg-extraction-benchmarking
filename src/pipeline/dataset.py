"""Dataset loading and management"""
import logging
import pandas as pd

from ..models.config import DatasetConfig

logger = logging.getLogger(__name__)


class DatasetLoader:
    """Handles dataset loading from various formats"""
    
    LOADERS = {
        "csv": pd.read_csv,
        "jsonl": lambda p: pd.read_json(p, lines=True),
        "parquet": pd.read_parquet,
        "pickle": pd.read_pickle
    }
    
    @staticmethod
    def load(config: DatasetConfig) -> pd.DataFrame:
        """Load and filter dataset based on configuration"""
        # Infer format if not specified
        fmt = config.format
        if not fmt:
            if config.path.endswith(".csv"):
                fmt = "csv"
            elif config.path.endswith((".jsonl", ".ndjson")):
                fmt = "jsonl"
            elif config.path.endswith(".parquet"):
                fmt = "parquet"
            elif config.path.endswith((".pkl", ".pickle")):
                fmt = "pickle"
            else:
                raise ValueError(f"Cannot infer format from {config.path}")
        
        if fmt not in DatasetLoader.LOADERS:
            raise ValueError(f"Unsupported format: {fmt}")
        
        logger.info(f"Loading dataset: {config.path} (format: {fmt})")
        
        try:
            df = DatasetLoader.LOADERS[fmt](config.path)
        except FileNotFoundError:
            raise FileNotFoundError(f"Dataset file not found: {config.path}")
        except Exception as e:
            raise ValueError(f"Failed to load dataset: {e}")
        
        # Normalize columns
        if config.text_col not in df.columns:
            raise ValueError(f"Missing required column: {config.text_col}")
        
        if config.id_col not in df.columns:
            logger.warning(f"Column '{config.id_col}' not found, creating sequential IDs")
            df[config.id_col] = range(len(df))
        
        result_df = df[[config.id_col, config.text_col]].rename(
            columns={config.id_col: "id", config.text_col: "text"}
        )
        
        # Preserve link column if present
        if "link" in df.columns:
            result_df["link"] = df["link"]
        
        # Apply filters
        if config.limit:
            result_df = result_df.iloc[:config.limit]
            logger.info(f"Selected first {config.limit} documents")
        elif config.end is not None:
            result_df = result_df.iloc[config.start:config.end]
            logger.info(f"Selected documents {config.start} to {config.end}")
        elif config.start > 0:
            result_df = result_df.iloc[config.start:]
            logger.info(f"Selected documents from {config.start} onward")
        else:
            logger.info(f"Processing all {len(result_df)} documents")
        
        if result_df.empty:
            logger.warning("Dataset is empty after filtering")
        
        return result_df