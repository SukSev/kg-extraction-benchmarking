"""Relation schema loading and management"""
import logging
from typing import Dict, List, Optional
import yaml

logger = logging.getLogger(__name__)


class RelationSchemaLoader:
    """Handles relation schema loading and validation"""
    
    @staticmethod
    def load(schema_path: str) -> Dict:
        """Load relation schema configuration"""
        try:
            with open(schema_path, "r", encoding="utf-8") as f:
                schema = yaml.safe_load(f)
            
            # Validate schema structure
            RelationSchemaLoader._validate_schema(schema)
            
            logger.info(f"Loaded relation schema from {schema_path}")
            logger.info(f"  Schema version: {schema.get('schema_version', 'unknown')}")
            relations = schema.get('relations', {})
            logger.info(f"  Relations (DocRED format): {len(relations)}")
            
            return schema
            
        except FileNotFoundError:
            raise FileNotFoundError(f"Relation schema file not found: {schema_path}")
        except yaml.YAMLError as e:
            raise ValueError(f"Invalid YAML in relation schema: {e}")
    
    @staticmethod
    def _validate_schema(schema: Dict) -> None:
        """Validate DocRED relation schema structure"""
        if "schema_version" not in schema:
            logger.warning("Relation schema missing 'schema_version' field")
        
        if "relations" not in schema:
            raise ValueError("Relation schema missing 'relations' field")
        
        relations = schema["relations"]
        if not isinstance(relations, dict):
            raise ValueError("'relations' must be a dict")
        
        if len(relations) == 0:
            raise ValueError("'relations' dict cannot be empty")
        
        # Validate DocRED format: {relation_id: {label, description}}
        for rel_id, rel_info in relations.items():
            if not isinstance(rel_info, dict):
                raise ValueError(f"Relation '{rel_id}' must be a dict")
            if "label" not in rel_info:
                raise ValueError(f"Relation '{rel_id}' missing 'label' field")
            
            # Validate relation ID format (should start with P)
            if not rel_id.startswith("P") or not rel_id[1:].isdigit():
                logger.warning(f"Relation ID '{rel_id}' does not match expected format (P###)")
    
    @staticmethod
    def get_allowed_relations(schema: Dict, subject_type: Optional[str] = None, object_type: Optional[str] = None) -> List[str]:
        """Get all allowed relation labels from DocRED schema"""
        relations = schema.get("relations", {})
        return [rel_info.get("label", "") for rel_info in relations.values() if rel_info.get("label")]
    
    @staticmethod
    def render_for_prompt(entity_schema: Dict, relation_schema: Dict) -> Dict[str, str]:
        """Convert DocRED relation schema into prompt-ready strings"""
        # Get entity types from DocRED schema
        entity_types = entity_schema.get("entity_types", [])

        # Support both list and dict formats, mirroring entity prompt behaviour
        if isinstance(entity_types, dict):
            # Use the keys (e.g. PER, ORG) as canonical type identifiers
            entity_type_keys = list(entity_types.keys())
            entity_types_str = "\n".join(
                [f"- {k} ({v})" for k, v in entity_types.items()]
            )
        else:
            entity_type_keys = entity_types
            entity_types_str = "\n".join([f"- {t}" for t in entity_types])
        
        # Build relation mappings for prompts (LLM sees only labels + descriptions)
        relations = relation_schema.get("relations", {})
        mapping_lines = []
        for rel_id, rel_info in sorted(relations.items()):
            label = rel_info.get("label", "")
            description = rel_info.get("description", "")
            if description:
                # Truncate long descriptions
                desc_preview = description[:2000] + "..." if len(description) > 2000 else description
                # Show human-readable label and description, hide internal relation ID
                mapping_lines.append(f"  - {label}: {desc_preview}")
            else:
                mapping_lines.append(f"  - {label}")
        relation_mappings = "\n".join(mapping_lines)
        
        return {
            # Relation prompts expect {{entity_types_str}} to render the
            # human-readable list of allowed entity types.
            "entity_types_str": entity_types_str,
            "relation_mappings": relation_mappings,
        }