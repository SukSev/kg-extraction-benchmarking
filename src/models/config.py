"""Configuration models"""
from pathlib import Path
from typing import List, Optional, Dict
from pydantic import BaseModel, Field, field_validator, model_validator


class ApiConfig(BaseModel):
    """API configuration"""
    base_url: str = Field(description="API base URL")
    api_key_env: str = Field(description="Environment variable for API key")


class GLiNERConfig(BaseModel):
    """GLiNER model configuration"""
    enabled: bool = Field(default=False, description="Enable GLiNER for entity extraction")
    model_name: str = Field(
        default="urchade/gliner_multi_pii-v1",
        description="HuggingFace model identifier"
    )
    device: str = Field(default="cpu", description="Device to run on (cpu, cuda, mps)")
    threshold: float = Field(default=0.5, ge=0.0, le=1.0, description="Confidence threshold")
    entity_labels: Optional[List[str]] = Field(
        default=None,
        description="List of entity labels to extract (if None, infers from schema)"
    )
    label_to_type_map: Optional[Dict[str, str]] = Field(
        default=None,
        description="Mapping from GLiNER labels to DocRED entity types (e.g., {'person': 'PER', 'organization': 'ORG'})"
    )
    mode: str = Field(
        default="hybrid",
        description="Extraction mode: 'gliner_only' or 'hybrid' (GLiNER entities + LLM relations)"
    )
    
    @field_validator('mode')
    @classmethod
    def validate_mode(cls, v: str) -> str:
        if v not in ["gliner_only", "hybrid"]:
            raise ValueError("mode must be 'gliner_only' or 'hybrid'")
        return v


class DefaultsConfig(BaseModel):
    """Default extraction parameters"""
    model: str = Field(description="Model name to use")
    temperature: float = Field(ge=0.0, le=2.0, description="Sampling temperature")
    top_p: float = Field(default=1.0, ge=0.0, le=1.0, description="Top-p sampling parameter")
    seed: Optional[int] = Field(default=None, description="Random seed for reproducibility")
    max_retries: int = Field(default=5, ge=1, description="Maximum retry attempts")
    max_tokens: Optional[int] = Field(default=4096, ge=1, description="Maximum tokens for LLM completion response")
    truncate_chars: int = Field(gt=0, description="Maximum characters per document")
    two_step: bool = Field(default=True, description="Use two-step extraction")
    constrain_relations: bool = Field(
        default=False,
        description="Enum-constrain relation predicates during generation (prevents out-of-schema predicates)"
    )
    reasoning_effort: Optional[str] = Field(
        default="none",
        description=(
            "OpenRouter `reasoning.effort` value sent on every chat completion. "
            "Default 'none' suppresses chain-of-thought / reasoning tokens for "
            "providers that support it, matching the fine-tuning notebook's "
            "<think>-token suppression. Set to null to omit the field entirely."
        ),
    )
    request_timeout_s: float = Field(
        default=120.0,
        gt=0,
        description=(
            "Per-request HTTP timeout (seconds) for chat completions. "
            "Long enough for slow reasoning models, short enough that a hung "
            "request does not stall a multi-document run."
        ),
    )
    cache_path: str = Field(description="Path to cache file")
    cache_save_every: int = Field(default=10, ge=1, description="Save cache every N operations")
    results_dir: str = Field(description="Results output directory")


class PromptsConfig(BaseModel):
    """Prompt file paths"""
    entities: str = Field(default="prompts/02_entity_extraction_v4.yaml")
    relations: str = Field(default="prompts/03_relation_extraction_v4.yaml")
    general: str = Field(default="prompts/01_general_kg_v6.yaml")


class DatasetConfig(BaseModel):
    """Dataset configuration"""
    path: str = Field(description="Path to dataset file")
    format: Optional[str] = Field(default=None, description="Dataset format (csv, jsonl, parquet, pickle)")
    id_col: str = Field(default="id", description="ID column name")
    text_col: str = Field(default="text", description="Text column name")
    start: int = Field(default=0, ge=0, description="Start index")
    end: Optional[int] = Field(default=None, description="End index")
    limit: Optional[int] = Field(default=None, ge=1, description="Limit number of documents")
    
    @model_validator(mode='after')
    def validate_indices(self):
        """Validate start/end/limit combinations"""
        if self.end is not None and self.end <= self.start:
            raise ValueError("end must be greater than start")
        if self.limit is not None and (self.end is not None or self.start > 0):
            raise ValueError("Cannot use limit with start/end")
        return self


class Config(BaseModel):
    """Main configuration model"""
    api: ApiConfig
    defaults: DefaultsConfig
    gliner: Optional[GLiNERConfig] = Field(default=None, description="GLiNER configuration")
    entity_schema: str = Field(default="entity_schema.yaml")
    relation_schema: str = Field(default="relation_schema.yaml")
    prompts: PromptsConfig
    dataset: DatasetConfig
    models: List[str] = Field(default_factory=list, description="Models to run")

    @model_validator(mode='before')
    @classmethod
    def fill_default_models(cls, data):
        """Populate `models` from `defaults.model` when absent or empty.

        Runs before construction so the final model never needs to be mutated
        after validation.
        """
        if isinstance(data, dict) and not data.get('models'):
            defaults = data.get('defaults', {})
            if isinstance(defaults, dict) and 'model' in defaults:
                data['models'] = [defaults['model']]
        return data

    @model_validator(mode='after')
    def validate_paths(self):
        """Validate and create necessary directories"""
        # Validate cache directory
        cache_path = Path(self.defaults.cache_path)
        cache_dir = cache_path.parent
        if not cache_dir.exists():
            try:
                cache_dir.mkdir(parents=True, exist_ok=True)
            except Exception as e:
                raise ValueError(f"Cannot create cache directory {cache_dir}: {e}")
        
        # Validate results directory
        results_dir = Path(self.defaults.results_dir)
        if not results_dir.exists():
            try:
                results_dir.mkdir(parents=True, exist_ok=True)
            except Exception as e:
                raise ValueError(f"Cannot create results directory {results_dir}: {e}")
        
        return self
    
    @classmethod
    def from_yaml(cls, path: str) -> "Config":
        """Load configuration from YAML file"""
        import yaml
        with open(path, "r") as f:
            data = yaml.safe_load(f)
        return cls(**data)