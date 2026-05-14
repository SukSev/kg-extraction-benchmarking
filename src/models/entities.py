"""Entity models for knowledge graph extraction"""
from typing import Dict, List, Any, Tuple, Optional
from enum import Enum
from pydantic import BaseModel, Field, field_validator, model_validator

from ..utils.text import normalize_name as _normalize_name


class EntitySource(BaseModel):
    """Source location of entity mention in text"""
    start: int = Field(ge=0, description="Start character index")
    end: int = Field(ge=0, description="End character index")
    
    @model_validator(mode='after')
    def validate_range(self):
        if self.end <= self.start:
            raise ValueError("end must be greater than start")
        return self


class Entity(BaseModel):
    """Extracted entity with metadata (DocRED-compatible)"""
    name: str = Field(min_length=1, description="Entity name")
    type: str = Field(min_length=1, description="Entity type (PER, ORG, LOC, TIME, NUM, MISC)")
    alias: List[str] = Field(default_factory=list, description="Alternative names")
    source: Optional[List[EntitySource]] = Field(default=None, description="Text locations")
    
    @field_validator('name')
    @classmethod
    def normalize_name(cls, v: str) -> str:
        """Normalize entity name"""
        if not v or not isinstance(v, str):
            raise ValueError("Name must be non-empty string")
        return _normalize_name(v)

    @field_validator('type')
    @classmethod
    def uppercase_type(cls, v: str) -> str:
        """Normalize type to uppercase"""
        return v.strip().upper()
    
    def validate_against_schema(self, schema: Dict) -> Tuple[bool, List[str]]:
        """Validate entity against loaded schema, return (is_valid, errors)"""
        errors = []
        
        # Check type is allowed
        types = schema.get("entity_types", {})

        if isinstance(types, dict):
            allowed_types = list(types.keys())
        else:
            allowed_types = types

        if self.type not in allowed_types:
            errors.append(
                f"Unknown entity type '{self.type}'. Allowed types: {allowed_types}"
            )
        
        return len(errors) == 0, errors


def create_dynamic_entity_model(schema: Dict) -> type[BaseModel]:
    """
    Create a Pydantic model with constrained enums from schema.
    This ensures the LLM can only generate valid types (DocRED-compatible).
    """
    # Create enum for types (DocRED: PER, ORG, LOC, TIME, NUM, MISC)
    types = schema.get("entity_types", {})
    entity_types = list(types.keys()) if isinstance(types, dict) else types

    type_enum = Enum('EntityType', {t: t for t in entity_types})
    
    # Dynamic Entity model with constrained fields (simplified for DocRED)
    class DynamicEntity(BaseModel):
        name: str = Field(min_length=1)
        type: type_enum  # Constrained to schema types
        alias: List[str] = Field(default_factory=list)
        source: List[EntitySource] = Field(default_factory=list)
        
        @field_validator('name')
        @classmethod
        def normalize_name(cls, v: str) -> str:
            return _normalize_name(v)
        
        def validate_against_schema(self, schema_dict: Dict) -> Tuple[bool, List[str]]:
            """Additional validation beyond Pydantic"""
            errors = []
            allowed_types = schema_dict.get("entity_types", [])
            
            # Check type is allowed
            if self.type.value not in allowed_types:
                errors.append(
                    f"Unknown entity type '{self.type.value}'. "
                    f"Allowed types: {allowed_types}"
                )
            
            return len(errors) == 0, errors
    
    return DynamicEntity