"""What a vision model is asked for, and the cleanup of its answer. Shared by
the backends that put the question in words."""

from __future__ import annotations

import re

#: Asks for the comma-separated phrasing a generation prompt wants; a
#: chat-tuned model answers in prose otherwise. An instruction to the model, so
#: it is not translated.
DEFAULT_INSTRUCTION = (
    "Describe this image as a Stable Diffusion generation prompt. "
    "Give comma-separated descriptive phrases covering subject, setting, "
    "composition, lighting, colour palette, artistic style and mood. "
    "Be specific and concrete. Do not write full sentences and do not "
    "explain what you are doing."
)

#: Lead-ins a chat-tuned model can open with. They are prose framing,
#: not image content, so they are noise in a generation prompt. Anchored at the
#: start and matched case-insensitively; only one is stripped, because a second
#: match is more likely to be real description than another lead-in.
_LEAD_IN_PATTERN = re.compile(
    r"^\s*(?:"
    r"(?:in\s+)?(?:the|this)\s+(?:image|picture|photo|photograph|artwork|illustration|scene)"
    r"(?:\s+\w+){0,3}?\s*(?:,|:|\s)\s*(?:we\s+see|you\s+can\s+see|there\s+is|there\s+are|"
    r"shows|depicts|features|displays|captures|portrays|is\s+of)"
    r"|sure[,!]?\s+(?:here(?:'s| is)[^.:]*[.:])?"
    r")\s*",
    re.IGNORECASE,
)


def strip_lead_in(text: str) -> str:
    """Drop a natural-language opener from a model's description.

    "The image shows a red car" is not a usable generation prompt; "a red car"
    is. Returns the text unchanged when nothing matches, and never returns an
    empty string in place of a non-empty one -- a description that is *only* a
    lead-in is better shown to the user than silently blanked.
    """
    if not text:
        return ""
    stripped = _LEAD_IN_PATTERN.sub("", text, count=1).strip()
    if not stripped:
        return text.strip()
    return stripped[0].lower() + stripped[1:] if stripped[:1].isupper() else stripped


def instruction_for(prompt_hint: str = "") -> str:
    """The standing instruction followed by the user's hint. The hint narrows
    what to look at and does not say what shape the answer should take, so it
    does not replace the instruction."""
    hint = (prompt_hint or "").strip()
    return f"{DEFAULT_INSTRUCTION} {hint}" if hint else DEFAULT_INSTRUCTION
