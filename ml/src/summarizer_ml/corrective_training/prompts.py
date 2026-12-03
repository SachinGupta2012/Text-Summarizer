"""Production-aligned prompts used by corrective training and deployment."""

from summarizer_ml.training_data.models import ChatMessage, ChatRole

PRODUCTION_SYSTEM_PROMPT = (
    "You are a precise document summarization assistant. Preserve important facts, entities, "
    "decisions, obligations, and conclusions. Do not invent information. Return only the summary."
)

WORD_TARGETS = {1: (60, 100), 2: (120, 180), 3: (200, 280)}


def build_production_prompt(
    source: str,
    mode: str,
    length: int,
    *,
    focus: str | None = None,
) -> tuple[ChatMessage, ...]:
    """Build the frozen small-scale v1 prompt used during training and inference."""

    if mode not in {"paragraph", "bullet_points"}:
        raise ValueError("Unsupported summary mode.")
    if length not in WORD_TARGETS:
        raise ValueError("Corrective training supports summary lengths 1 through 3.")
    minimum, maximum = WORD_TARGETS[length]
    style = (
        "Use concise bullet points with one grounded idea per bullet."
        if mode == "bullet_points"
        else "Write a coherent paragraph summary."
    )
    focus_text = f" Prioritize this request: {focus.strip()}." if focus and focus.strip() else ""
    instruction = (
        f"Summarize the following document.{focus_text} {style} Aim for {minimum}-{maximum} "
        "words when the source contains enough information. Keep every name, number, percentage, "
        "date, comparison, condition, and negation attached to the correct entity. Copy important "
        "numbers exactly; do not calculate new values or infer rankings."
    )
    return (
        ChatMessage(role=ChatRole.SYSTEM, content=PRODUCTION_SYSTEM_PROMPT),
        ChatMessage(
            role=ChatRole.USER,
            content=f"{instruction}\n\n<source>\n{source}\n</source>",
        ),
    )
