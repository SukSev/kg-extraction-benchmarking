"""Prompt loading and rendering"""
import hashlib
import logging
import re
from pathlib import Path
from typing import Dict
import yaml

from .entity_schema import EntitySchemaLoader
from .relation_schema import RelationSchemaLoader

logger = logging.getLogger(__name__)


# Placeholders substituted at call time (per-document), not at load time.
_GENERAL_RUNTIME = frozenset({"text"})
_ENTITY_RUNTIME = frozenset({"text"})
_RELATION_RUNTIME = frozenset({"text", "entity_block"})

_PLACEHOLDER_RE = re.compile(r"\{\{([a-zA-Z_][a-zA-Z0-9_]*)\}\}")


def _check_unresolved(rendered: str, allowed_runtime: frozenset, path: str) -> None:
    """Raise if any placeholder other than known runtime ones remains."""
    found = {m.group(1) for m in _PLACEHOLDER_RE.finditer(rendered)}
    leaked = found - allowed_runtime
    if leaked:
        raise ValueError(
            f"Unresolved placeholders in {path}: {sorted(leaked)}. "
            f"Allowed runtime placeholders: {sorted(allowed_runtime)}"
        )


class PromptLoader:
    """Handles prompt loading and schema injection"""

    @staticmethod
    def render_runtime(template: str, **kwargs: str) -> str:
        """Substitute runtime placeholders (e.g. {{text}}, {{entity_block}}).

        Schema placeholders are substituted at load time; this helper
        substitutes per-document placeholders at call time.
        """
        rendered = template
        for key, value in kwargs.items():
            rendered = rendered.replace(f"{{{{{key}}}}}", value)
        return rendered
    
    @staticmethod
    def load_general_prompt(
        prompt_path: str,
        entity_schema: Dict,
        relation_schema: Dict
    ) -> Dict:
        """Load general one-step extraction prompt with entity + relation schema injection"""
        try:
            with open(prompt_path, "r", encoding="utf-8") as f:
                prompt_data = yaml.safe_load(f)
        except FileNotFoundError:
            raise FileNotFoundError(f"Prompt file not found: {prompt_path}")
        except yaml.YAMLError as e:
            raise ValueError(f"Invalid YAML in prompt file: {e}")

        # Get template text
        template_text = prompt_data.get("prompt_template") or prompt_data.get("prompt")
        if not template_text:
            raise ValueError(
                f"Prompt file {prompt_path} missing 'prompt_template' or 'prompt' field"
            )

        # Render schemas independently
        entity_strings = EntitySchemaLoader.render_for_prompt(entity_schema)
        relation_strings = RelationSchemaLoader.render_for_prompt(
            entity_schema, relation_schema
        )

        # Merge placeholders (no overlap by design)
        schema_strings = {**entity_strings, **relation_strings}

        rendered_prompt = template_text
        for key, value in schema_strings.items():
            rendered_prompt = rendered_prompt.replace(f"{{{{{key}}}}}", value)

        # Only runtime placeholders may remain after schema injection.
        _check_unresolved(rendered_prompt, _GENERAL_RUNTIME, prompt_path)

        # Hash includes prompt text + BOTH schemas
        schema_hash = hashlib.sha256(
            (yaml.dump(entity_schema) + yaml.dump(relation_schema)).encode()
        ).hexdigest()[:16]
        combined_text = rendered_prompt + schema_hash
        prompt_hash = hashlib.sha256(combined_text.encode()).hexdigest()[:16]

        name = prompt_data.get("name") or Path(prompt_path).stem

        logger.info(f"Loaded general prompt: {name} (hash: {prompt_hash})")

        return {
            "name": name,
            "text": rendered_prompt,
            "hash": prompt_hash,
            "entity_schema": entity_schema,
            "relation_schema": relation_schema,
            "entity_schema_version": entity_schema.get("schema_version", "unknown"),
            "relation_schema_version": relation_schema.get("schema_version", "unknown"),
        }

    @staticmethod
    def load_entity_prompt(prompt_path: str, entity_schema: Dict) -> Dict:
        """Load entity extraction prompt with schema injection"""
        try:
            with open(prompt_path, "r", encoding="utf-8") as f:
                prompt_data = yaml.safe_load(f)
        except FileNotFoundError:
            raise FileNotFoundError(f"Prompt file not found: {prompt_path}")
        except yaml.YAMLError as e:
            raise ValueError(f"Invalid YAML in prompt file: {e}")
        
        # Get template text
        template_text = prompt_data.get("prompt_template") or prompt_data.get("prompt") or ""
        if not template_text:
            raise ValueError(f"Prompt file {prompt_path} missing 'prompt_template' or 'prompt' field")
        
        # Render schema into prompt
        schema_strings = EntitySchemaLoader.render_for_prompt(entity_schema)
        rendered_prompt = template_text
        for key, value in schema_strings.items():
            rendered_prompt = rendered_prompt.replace(f"{{{{{key}}}}}", value)

        # Only runtime placeholders may remain after schema injection.
        _check_unresolved(rendered_prompt, _ENTITY_RUNTIME, prompt_path)

        # Create hash
        schema_hash = hashlib.sha256(yaml.dump(entity_schema).encode()).hexdigest()[:16]
        combined_text = rendered_prompt + schema_hash
        prompt_hash = hashlib.sha256(combined_text.encode()).hexdigest()[:16]

        name = prompt_data.get("name") or Path(prompt_path).stem

        logger.info(f"Loaded entity prompt: {name} (hash: {prompt_hash})")
        
        return {
            "name": name,
            "text": rendered_prompt,
            "hash": prompt_hash,
            "schema_version": entity_schema.get("schema_version", "unknown"),
            "schema": entity_schema
        }
    
    @staticmethod
    def load_relation_prompt(
        prompt_path: str, 
        entity_schema: Dict, 
        relation_schema: Dict
    ) -> Dict:
        """Load relation extraction prompt with both schemas injection"""
        try:
            with open(prompt_path, "r", encoding="utf-8") as f:
                prompt_data = yaml.safe_load(f)
        except FileNotFoundError:
            raise FileNotFoundError(f"Prompt file not found: {prompt_path}")
        except yaml.YAMLError as e:
            raise ValueError(f"Invalid YAML in prompt file: {e}")
        
        # Get template text
        template_text = prompt_data.get("prompt_template") or prompt_data.get("prompt") or ""
        if not template_text:
            raise ValueError(f"Prompt file {prompt_path} missing 'prompt_template' or 'prompt' field")
        
        # Render schemas into prompt
        schema_strings = RelationSchemaLoader.render_for_prompt(entity_schema, relation_schema)
        rendered_prompt = template_text
        for key, value in schema_strings.items():
            rendered_prompt = rendered_prompt.replace(f"{{{{{key}}}}}", value)

        # Only runtime placeholders may remain after schema injection.
        _check_unresolved(rendered_prompt, _RELATION_RUNTIME, prompt_path)

        # Create hash including both schemas
        schema_hash = hashlib.sha256(
            (yaml.dump(entity_schema) + yaml.dump(relation_schema)).encode()
        ).hexdigest()[:16]
        combined_text = rendered_prompt + schema_hash
        prompt_hash = hashlib.sha256(combined_text.encode()).hexdigest()[:16]

        name = prompt_data.get("name") or Path(prompt_path).stem

        logger.info(f"Loaded relation prompt: {name} (hash: {prompt_hash})")
        
        return {
            "name": name,
            "text": rendered_prompt,
            "hash": prompt_hash,
            "entity_schema": entity_schema,
            "relation_schema": relation_schema
        }
    
    @staticmethod
    def load_all_prompts(
        general_prompt_path: str,
        entity_prompt_path: str,
        relation_prompt_path: str,
        entity_schema: Dict,
        relation_schema: Dict
    ) -> Dict:
        """Load all prompts with schema injection"""
        prompts = {}
        
        # Load general one-step extraction prompt
        prompts["general"] = PromptLoader.load_general_prompt(
            general_prompt_path, entity_schema, relation_schema
        )

        # Load entity extraction prompt
        prompts["entities"] = PromptLoader.load_entity_prompt(
            entity_prompt_path, entity_schema
        )
        
        # Load relation extraction prompt
        prompts["relations"] = PromptLoader.load_relation_prompt(
            relation_prompt_path, entity_schema, relation_schema
        )
        
        # Store schema references
        prompts["entity_schema"] = entity_schema
        prompts["relation_schema"] = relation_schema
        
        # Create combined hash
        combined_text = (
            prompts["entities"]["text"] + "\n---\n" + 
            prompts["relations"]["text"] +
            prompts["entities"]["schema_version"] +
            relation_schema.get("schema_version", "1.0")
        )
        prompts["combined_hash"] = hashlib.sha256(combined_text.encode()).hexdigest()[:16]
        
        logger.info(f"Combined prompt hash: {prompts['combined_hash']}")
        logger.info(f"Entity schema version: {prompts['entities']['schema_version']}")
        logger.info(f"Relation schema version: {relation_schema.get('schema_version', '1.0')}")
        
        return prompts