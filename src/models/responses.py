"""Response models for extraction results"""
from typing import Dict, List, Optional
from pydantic import BaseModel, Field

from .entities import Entity
from .relations import RelationTriple


class EntityExtractionResponse(BaseModel):
    """Response format for entity extraction step"""
    entities: List[Entity] = Field(default_factory=list, description="Extracted entities")


class RelationExtractionResponse(BaseModel):
    """Response format for relation extraction with relation tracking"""
    triples: List[RelationTriple] = Field(default_factory=list, description="Extracted triples")

class GeneralExtractionResponse(BaseModel):
    """Response format for general extraction"""
    entities: List[Entity] = Field(default_factory=list, description="Extracted entities")
    triples: List[RelationTriple] = Field(default_factory=list, description="Extracted triples")


def create_constrained_relation_response(relation_schema: Dict) -> type[BaseModel]:
    """Build a RelationExtractionResponse where the predicate field is Enum-constrained."""
    from .relations import create_dynamic_relation_model

    ConstrainedTriple = create_dynamic_relation_model(relation_schema)

    class ConstrainedRelationExtractionResponse(BaseModel):
        triples: List[ConstrainedTriple] = Field(default_factory=list, description="Extracted triples")

    return ConstrainedRelationExtractionResponse


def create_dynamic_general_response(entity_schema: Dict) -> type[BaseModel]:
    """Build a GeneralExtractionResponse with entity types Enum-constrained.

    Mirrors the two-step entity stage so single-step extraction also constrains
    entity types at decode time. Predicates remain free-form here; use
    ``create_constrained_general_response`` to constrain both.
    """
    from .entities import create_dynamic_entity_model

    DynamicEntity = create_dynamic_entity_model(entity_schema)

    class DynamicGeneralExtractionResponse(BaseModel):
        entities: List[DynamicEntity] = Field(default_factory=list, description="Extracted entities")
        triples: List[RelationTriple] = Field(default_factory=list, description="Extracted triples")

    return DynamicGeneralExtractionResponse


def create_constrained_general_response(entity_schema: Dict, relation_schema: Dict) -> type[BaseModel]:
    """Build a GeneralExtractionResponse with entity types AND predicates Enum-constrained."""
    from .entities import create_dynamic_entity_model
    from .relations import create_dynamic_relation_model

    DynamicEntity = create_dynamic_entity_model(entity_schema)
    ConstrainedTriple = create_dynamic_relation_model(relation_schema)

    class ConstrainedGeneralExtractionResponse(BaseModel):
        entities: List[DynamicEntity] = Field(default_factory=list, description="Extracted entities")
        triples: List[ConstrainedTriple] = Field(default_factory=list, description="Extracted triples")

    return ConstrainedGeneralExtractionResponse