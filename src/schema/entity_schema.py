"""Entity schema loading and management"""
import logging
from typing import Dict
import yaml

logger = logging.getLogger(__name__)


class EntitySchemaLoader:
    """Handles entity schema loading and validation"""
    
    @staticmethod
    def load(schema_path: str) -> Dict:
        """Load entity schema configuration"""
        try:
            with open(schema_path, "r", encoding="utf-8") as f:
                schema = yaml.safe_load(f)
            
            # Validate schema structure
            EntitySchemaLoader._validate_schema(schema)
            
            logger.info(f"Loaded entity schema from {schema_path}")
            logger.info(f"  Schema version: {schema.get('schema_version', 'unknown')}")
            types = schema.get("entity_types", {})
            if isinstance(types, dict):
                logger.info(f"  Entity types: {list(types.keys())}")
            else:
                logger.info(f"  Entity types: {types}")
            
            return schema
            
        except FileNotFoundError:
            raise FileNotFoundError(f"Entity schema file not found: {schema_path}")
        except yaml.YAMLError as e:
            raise ValueError(f"Invalid YAML in entity schema: {e}")
    
    @staticmethod
    def _validate_schema(schema: Dict) -> None:
        """Validate DocRED entity schema structure"""
        if "schema_version" not in schema:
            logger.warning("Entity schema missing 'schema_version' field")
        
        if "entity_types" not in schema:
            raise ValueError("Entity schema missing 'entity_types' field (DocRED format required)")
        
        entity_types = schema["entity_types"]
        if isinstance(entity_types, list):
            if len(entity_types) == 0:
                raise ValueError("'entity_types' list must be non-empty")

        elif isinstance(entity_types, dict):
            if len(entity_types) == 0:
                raise ValueError("'entity_types' dict must be non-empty")
        else:
            raise ValueError("'entity_types' must be either a list or dict")

    @staticmethod
    def render_for_prompt(schema: Dict) -> Dict[str, str]:
        """Convert entity schema into prompt-ready strings"""
        types = schema.get("entity_types", [])

        # Support both list and dict formats
        if isinstance(types, dict):
            type_keys = list(types.keys())
            allowed_types = "\n  ".join([f"- {k} ({v})" for k, v in types.items()])
        else:
            type_keys = types
            allowed_types = "\n  ".join([f"- {t}" for t in types])

        type_list = " | ".join(type_keys)

        return {
            "allowed_types": allowed_types,
            "collection_mappings": "",
            "properties_schema": "",
            "type_list": type_list
        }