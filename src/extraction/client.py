"""Outlines-based client for structured generation"""
import json
import logging
import os
import random
import time
from typing import Any, Dict, Optional

import outlines
from openai import OpenAI
from pydantic import BaseModel

logger = logging.getLogger(__name__)


def _fix_strict_schema(obj):
    """Recursively fix a JSON schema for OpenAI strict mode.

    1. Remove sibling keywords next to ``$ref`` (forbidden by strict mode).
    2. Ensure every ``object`` node has ``required`` listing all its
       ``properties`` keys (strict mode rejects missing/incomplete ``required``).
    """
    if isinstance(obj, dict):
        # $ref must be the only key
        if "$ref" in obj:
            return {"$ref": obj["$ref"]}

        fixed = {k: _fix_strict_schema(v) for k, v in obj.items()}

        # Ensure required lists all properties for object types
        if fixed.get("type") == "object" and "properties" in fixed:
            fixed["required"] = sorted(fixed["properties"].keys())

        return fixed
    if isinstance(obj, list):
        return [_fix_strict_schema(item) for item in obj]
    return obj


def _build_strict_response_format(schema: type[BaseModel]) -> Dict:
    """Build an OpenAI ``json_schema`` response_format from a Pydantic model.

    Uses Outlines' own adapter so that enum fields, ``$defs``, etc. are
    serialised exactly as the provider expects (``additionalProperties: false``
    everywhere, ``strict: true``).  Then applies fixes for strict-mode
    requirements: strips ``$ref`` siblings and ensures ``required`` is
    complete on every object node.
    """
    from outlines.models.openai import OpenAITypeAdapter

    adapter = OpenAITypeAdapter()
    fmt = adapter.format_output_type(schema)

    # Fix the inner JSON schema dict
    inner = fmt.get("response_format", {}).get("json_schema", {})
    if "schema" in inner:
        inner["schema"] = _fix_strict_schema(inner["schema"])

    return fmt


class OutlinesModelClient:
    """Client for structured generation via the OpenAI-compatible API.

    Supports two schema-enforcement modes controlled per-call via the
    *constrain* flag on :meth:`complete_structured`:

    * **Unconstrained** (``constrain=False``, default) — sends
      ``response_format: {type: json_object}``; the provider returns
      arbitrary JSON and the response is validated post-hoc with Pydantic.
    * **Constrained** (``constrain=True``) — sends
      ``response_format: {type: json_schema, …, strict: true}``; the
      provider performs constrained decoding so that the output is
      *guaranteed* to conform to the schema (including enum fields).
    """

    def __init__(
        self,
        base_url: str,
        api_key_env: str,
        seed: Optional[int] = None,
        max_retries: int = 5,
        reasoning_effort: Optional[str] = "none",
        request_timeout_s: float = 120.0,
    ):
        api_key = os.getenv(api_key_env)
        if not api_key:
            raise RuntimeError(f"Environment variable {api_key_env} not set")

        self.openai_client = OpenAI(
            base_url=base_url,
            api_key=api_key,
            timeout=request_timeout_s,
        )
        self.seed = seed
        self.max_retries = max_retries
        self.reasoning_effort = reasoning_effort
        self.request_timeout_s = request_timeout_s

        logger.info(f"Initialized client with base_url={base_url}, timeout={request_timeout_s}s")
        if seed is not None:
            logger.info(f"Using seed: {seed}")
        if reasoning_effort is not None:
            logger.info(f"Reasoning effort: {reasoning_effort}")

    def complete_structured(
        self,
        prompt: str,
        model: str,
        schema: type[BaseModel],
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: Optional[int] = None,
        max_tokens: Optional[int] = None,
        constrain: bool = False
    ) -> Dict:
        """Generate structured output conforming to a Pydantic schema.

        Parameters
        ----------
        constrain
            When *True*, use ``json_schema`` response format with
            ``strict: true`` for provider-side constrained decoding.
            When *False* (default), use plain ``json_object`` mode
            and validate the response post-hoc with Pydantic.

        Returns
        -------
        dict
            ``parsed_response`` (Pydantic model), ``tokens_used``,
            ``latency_ms``, ``prompt_tokens``, ``completion_tokens``.
        """
        for attempt in range(self.max_retries):
            try:
                t0 = time.time()

                # Prepare generation parameters
                generation_params = {
                    "temperature": temperature,
                    "top_p": top_p,
                }
                if seed is not None:
                    generation_params["seed"] = seed
                elif self.seed is not None:
                    generation_params["seed"] = self.seed
                if max_tokens is not None:
                    generation_params["max_tokens"] = max_tokens

                # Choose response format
                if constrain:
                    response_format = _build_strict_response_format(schema)
                    logger.debug("Using json_schema constrained decoding")
                else:
                    response_format = {"response_format": {"type": "json_object"}}

                request_kwargs = {
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    **response_format,
                    **generation_params,
                }
                # OpenRouter-specific reasoning-effort flag. Suppresses chain-of-thought
                # tokens for providers that surface it. Omitted entirely when None.
                if self.reasoning_effort is not None:
                    request_kwargs["extra_body"] = {
                        "reasoning": {"effort": self.reasoning_effort}
                    }

                response = self.openai_client.chat.completions.create(**request_kwargs)

                choice = response.choices[0]
                content = choice.message.content
                if not content:
                    logger.warning(f"Empty response, finish_reason={choice.finish_reason}")
                    raise ValueError(f"Empty response from API (finish_reason={choice.finish_reason})")

                # Strip markdown code fences if present
                stripped = content.strip()
                if stripped.startswith("```"):
                    # Remove opening fence (```json or ```)
                    stripped = stripped.split("\n", 1)[1] if "\n" in stripped else stripped[3:]
                    # Remove closing fence
                    if stripped.rstrip().endswith("```"):
                        stripped = stripped.rstrip()[:-3].rstrip()
                    content = stripped

                # Parse and validate with Pydantic schema
                try:
                    json_data = json.loads(content)
                    parsed = schema.model_validate(json_data)
                except json.JSONDecodeError as e:
                    logger.error(f"Invalid JSON in response: {content[:200]}")
                    raise ValueError(f"Failed to parse JSON response: {e}")
                except Exception as e:
                    logger.error(f"Schema validation failed: {e}")
                    logger.debug(f"Response content: {content[:500]}")
                    raise ValueError(f"Response does not match schema: {e}")

                # Extract token usage
                usage = response.usage
                tokens_used = (usage.prompt_tokens + usage.completion_tokens) if usage else 0
                prompt_tokens = usage.prompt_tokens if usage else 0
                completion_tokens = usage.completion_tokens if usage else 0

                latency_ms = int((time.time() - t0) * 1000)

                logger.debug(
                    f"Structured generation completed in {latency_ms}ms "
                    f"({tokens_used} tokens, temp={temperature}, top_p={top_p}, "
                    f"constrained={constrain})"
                )

                return {
                    "parsed_response": parsed,
                    "tokens_used": tokens_used,
                    "latency_ms": latency_ms,
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens
                }

            except Exception as e:
                if attempt < self.max_retries - 1:
                    sleep_s = (2 ** attempt) + random.random()
                    logger.warning(
                        f"Retry {attempt + 1}/{self.max_retries} after {sleep_s:.1f}s: {e}"
                    )
                    time.sleep(sleep_s)
                else:
                    logger.error(f"Failed after {self.max_retries} attempts: {e}")
                    raise