"""LLM generation with structured output + JSON fallback."""
from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING

from openai import OpenAI

from .archive import ArchiveEntry
from .prompt import (
    AtomSitesOnlyBatch,
    AtomSitesOnlyOutput,
    BatchStructureOutput,
    CrystalStructureOutput,
    SeedCell,
    TemplateMode,
    build_prompt,
)

if TYPE_CHECKING:
    from .constraints import ConstraintSet

log = logging.getLogger(__name__)


def generate_structures(
    client: OpenAI,
    composition: str,
    demos: list[ArchiveEntry],
    batch_size: int,
    model: str = "gpt-4o-mini",
    temperature: float = 0.8,
    repetitive_structs: list[str] | None = None,
    constraint_instructions: str = "",
    constraints: "ConstraintSet | None" = None,
    template_mode: TemplateMode = "none",
    seed_cell: SeedCell | None = None,
) -> list[CrystalStructureOutput] | list[AtomSitesOnlyOutput]:
    """Call the LLM with structured output; fall back to JSON mode on failure.

    Return type depends on ``template_mode``: ``CrystalStructureOutput`` when
    ``"none"``, otherwise ``AtomSitesOnlyOutput`` (the cell is supplied by
    the harness via ``seed_cell``).
    """
    system_prompt, user_prompt = build_prompt(
        composition, demos, batch_size, repetitive_structs,
        constraint_instructions=constraint_instructions,
        constraints=constraints,
        template_mode=template_mode,
        seed_cell=seed_cell,
    )
    response_schema = (
        BatchStructureOutput if template_mode == "none" else AtomSitesOnlyBatch
    )

    try:
        response = client.beta.chat.completions.parse(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            response_format=response_schema,
            temperature=temperature,
        )
        result = response.choices[0].message.parsed
        if result is None:
            return []
        return result.structures
    except Exception as e:
        log.warning(f"[llm] Structured output failed ({e}), falling back to JSON mode.")
        try:
            schema_str = json.dumps(response_schema.model_json_schema(), indent=2)
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {
                        "role": "user",
                        "content": (
                            user_prompt
                            + f"\n\nRespond with valid JSON that matches this schema:\n{schema_str}"
                        ),
                    },
                ],
                response_format={"type": "json_object"},
                temperature=temperature,
            )
            raw = response.choices[0].message.content
            data = json.loads(raw)
            batch = response_schema.model_validate(data)
            return batch.structures
        except Exception as e2:
            log.error(f"[llm] Fallback also failed: {e2}")
            return []
