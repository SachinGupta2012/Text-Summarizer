"""Deterministic multi-entity scenarios for factual corrective fine-tuning."""

import hashlib
import random

from summarizer_ml.corrective_training.models import (
    CorrectiveExample,
    CorrectiveSplit,
    EntityBinding,
    SummaryMode,
)

_ENTITY_POOLS = {
    "qualification": ("Aster", "Boreal", "Cygnus", "Dorado"),
    "finance": ("Arbor Systems", "Beacon Labs", "Cobalt Works", "Delta Foods"),
    "operations": ("North District", "East District", "South District", "West District"),
}
_MONTHS = ("March", "May", "July", "September", "November")


def _identifier(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _format_summary(sentences: list[str], mode: str) -> str:
    if mode == "bullet_points":
        return "\n".join(f"- {sentence}" for sentence in sentences)
    return " ".join(sentences)


def generate_corrective_examples(
    count: int,
    split: CorrectiveSplit,
    *,
    seed: int,
    length_levels: tuple[int, ...] = (1, 2, 3),
) -> tuple[CorrectiveExample, ...]:
    """Generate disjoint, exactly verifiable entity-number association examples."""

    if count < 1:
        raise ValueError("Corrective example count must be positive.")
    if split not in {"train", "validation", "test"}:
        raise ValueError("Unsupported corrective split.")
    if not length_levels or any(level not in {1, 2, 3} for level in length_levels):
        raise ValueError("Corrective length levels must contain values from one through three.")
    randomizer = random.Random(f"{seed}:{split}")
    examples: list[CorrectiveExample] = []
    scenarios = tuple(_ENTITY_POOLS)
    for index in range(count):
        scenario = scenarios[index % len(scenarios)]
        entities = _ENTITY_POOLS[scenario]
        length = length_levels[index % len(length_levels)]
        mode: SummaryMode = "bullet_points" if index % 4 == 1 else "paragraph"
        source_sections: list[str] = []
        short_sentences: list[str] = []
        balanced_sentences: list[str] = []
        detailed_sentences: list[str] = []
        bindings: list[EntityBinding] = []
        for entity_index, entity in enumerate(entities):
            current = round(41 + entity_index * 9 + randomizer.random() * 5, 2)
            projected = round(current + 6 + randomizer.random() * 4, 2)
            remaining = 2 + entity_index
            required = 1 + entity_index
            budget = 7 + entity_index * 4 + randomizer.randrange(3)
            month = _MONTHS[(index + entity_index) % len(_MONTHS)]
            current_text = f"{current:.2f}%"
            projected_text = f"{projected:.2f}%"
            budget_text = f"{budget} million units"
            source_sections.append(
                f"{entity} currently records {current_text} and has {remaining} reviews remaining. "
                f"If {entity} completes exactly {required} reviews successfully, its projected "
                f"result is {projected_text}; this outcome must not be assigned to another entity. "
                f"Its approved budget is {budget_text}, with delivery due in {month}. The report "
                f"warns that missing the {month} deadline would leave the current {current_text} "
                "unchanged."
            )
            short_sentences.append(
                f"{entity} is at {current_text} and can reach {projected_text} by completing "
                f"exactly {required} of its {remaining} remaining reviews."
            )
            balanced_sentences.extend(
                (
                    short_sentences[-1],
                    f"{entity} has {budget_text} approved and a {month} delivery deadline.",
                )
            )
            detailed_sentences.extend(
                (
                    short_sentences[-1],
                    f"Its {budget_text} budget belongs only to {entity}, with delivery due in "
                    f"{month}.",
                    f"For {entity}, missing that deadline leaves the recorded result at "
                    f"{current_text}.",
                    f"The report keeps {entity}'s remaining reviews, projected result, budget, "
                    "and deadline separate from every other entity's conditions.",
                )
            )
            bindings.append(
                EntityBinding(
                    entity=entity,
                    values=(
                        current_text,
                        projected_text,
                        str(remaining),
                        str(required),
                        str(budget),
                        month,
                    ),
                )
            )
        summary_by_length = {
            1: short_sentences,
            2: balanced_sentences,
            3: detailed_sentences,
        }
        identity = f"{seed}:{split}:{scenario}:{index}"
        examples.append(
            CorrectiveExample(
                example_id=_identifier(identity),
                split=split,
                scenario=scenario,
                mode=mode,
                length=length,
                source="\n\n".join(source_sections),
                reference_summary=_format_summary(summary_by_length[length], mode),
                bindings=tuple(bindings),
            )
        )
    return tuple(examples)
