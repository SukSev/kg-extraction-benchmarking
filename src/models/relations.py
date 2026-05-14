"""Relation models for knowledge graph extraction"""
import re
from enum import Enum
from typing import Dict, List, Optional, Tuple
from pydantic import BaseModel, Field, field_validator

from ..utils.text import normalize_name as _normalize_name


class RelationTriple(BaseModel):
    """Enhanced triple with DocRED-compatible relation tracking"""
    subject: str = Field(min_length=1, description="Subject entity name")
    predicate: str = Field(min_length=1, description="Relation label (from DocRED schema)")
    object: str = Field(min_length=1, description="Object entity name")
    relation_id: Optional[str] = Field(default=None, description="DocRED relation ID (e.g., P108, P22)")
    is_new_relation: bool = Field(default=False, description="Whether this is a proposed new relation")
    
    @field_validator('subject', 'predicate', 'object')
    @classmethod
    def normalize_field(cls, v: str) -> str:
        """Normalize text fields"""
        if not v or not isinstance(v, str):
            raise ValueError("Field must be non-empty string")
        return _normalize_name(v)
    
    def validate_against_schema(
        self, 
        relation_schema: dict, 
        subject_type: Optional[str] = None, 
        object_type: Optional[str] = None
    ) -> Tuple[bool, List[str]]:
        """Validate relation against schema (DocRED format - flat relation list)"""
        errors = []
        
        # Get all allowed relation labels from schema
        relations = relation_schema.get("relations", {})
        allowed_labels = {rel_info.get("label", "").lower() for rel_info in relations.values()}
        
        # Check if predicate (label) is in schema
        predicate_lower = self.predicate.lower()
        if predicate_lower not in allowed_labels and not self.is_new_relation:
            # Try to find by relation_id if provided
            if self.relation_id and self.relation_id in relations:
                expected_label = relations[self.relation_id].get("label", "").lower()
                if predicate_lower != expected_label:
                    errors.append(
                        f"Predicate '{self.predicate}' does not match label for "
                        f"relation_id '{self.relation_id}' (expected: '{expected_label}')"
                    )
            else:
                errors.append(
                    f"Predicate '{self.predicate}' not found in schema. "
                    f"Set is_new_relation=true if proposing a new relation."
                )
        
        return len(errors) == 0, errors


def create_dynamic_relation_model(relation_schema: Dict) -> type[BaseModel]:
    """
    Create a Pydantic model with an Enum-constrained predicate field.

    When used with Outlines structured generation, the LLM can only produce
    predicate values that exist in the relation schema — eliminating
    out-of-schema predicates at generation time rather than post-hoc.
    """
    relations = relation_schema.get("relations", {})
    labels = sorted({
        info.get("label", "").strip().lower()
        for info in relations.values()
        if info.get("label")
    })

    if not labels:
        raise ValueError("Cannot create constrained relation model: no labels in schema")

    # Build enum: member names are sanitised labels, values are the original lowercase labels
    enum_members = {}
    for label in labels:
        safe_name = re.sub(r"[^a-z0-9]+", "_", label).strip("_")
        # Ensure uniqueness (very unlikely but safe)
        if safe_name in enum_members:
            safe_name = f"{safe_name}_{hash(label) % 10000}"
        enum_members[safe_name] = label

    PredicateEnum = Enum("PredicateEnum", enum_members)

    class ConstrainedRelationTriple(BaseModel):
        """Triple with predicate constrained to the relation schema."""
        subject: str = Field(min_length=1, description="Subject entity name")
        predicate: PredicateEnum = Field(description="Relation label (must be from schema)")
        object: str = Field(min_length=1, description="Object entity name")

        @field_validator('subject', 'object')
        @classmethod
        def normalize_field(cls, v: str) -> str:
            if not v or not isinstance(v, str):
                raise ValueError("Field must be non-empty string")
            return _normalize_name(v)

    return ConstrainedRelationTriple