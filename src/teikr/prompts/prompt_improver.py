"""Has the LLM rewrite a prompt while variables, choice sets, weights and
control words stay exactly as written.

Those parts are replaced by marks (``<#1>``) before the request and put back
afterwards. An answer that does not hold every mark exactly once is not used.
"""

from __future__ import annotations

import re

from extensions.llm import (
    PRIORITY_INTERACTIVE,
    CancelToken,
    GenerationRequest,
    LLMResponseException,
    Message,
)
from lib.translations import _
from teikr.config import config
from teikr.globals import BlacklistMode, PromptMode
from teikr.llm.request import request_text
from teikr.llm.settings import PURPOSE_PROMPT, get_llm_client
from teikr.prompts.blacklist import Blacklist
from teikr.prompts.prompter import Prompter
from teikr.prompts.similarity_choices import PLACEHOLDER_PATTERN, iter_choice_sets

MARK = "<#{0}>"
MARK_PATTERN = re.compile(r"<#(\d+)>")

_PROTECTED_PATTERN = re.compile("|".join((
    MARK_PATTERN.pattern,                   # text that looks like a mark
    PLACEHOLDER_PATTERN.pattern,
    r"<[A-Za-z]+:[^<>]+>",                  # <lora:name:0.8>
    r"@@\S+\.\S*[^\s,]",                    # @@file.txt
    Prompter.EXPANSION_VAR_PATTERN,         # $name, $$name, {Name}
    r"\bBREAK\b",
    r"\bembedding:[^\s,()]+",
)))
_WEIGHT_AT_END = re.compile(r":\s*-?(?:\d+\.?\d*|\.\d+)\s*$")

# Requests per improvement: one more when the marks did not survive.
ATTEMPTS = 2
# Lengths asked for, unless the prompt is longer already. The short one is
# about what a CLIP text encoder reads at a time.
SHORT_PROMPT_WORDS = 55
LONG_PROMPT_WORDS = 150

# Instructions to the model, so they are not translated.
SYSTEM_PROMPT = (
    "You improve prompts for image generation models. Rewrite the prompt you are "
    "given: keep its subject and intent, make vague parts concrete, add fitting "
    "details of composition, lighting and style, and remove repetitions and "
    "contradictions. Answer in the language of the prompt with comma-separated "
    "descriptive phrases only: no full sentences, no explanation, no heading, no "
    "quotation marks. Use at most {words} words."
)
MARKS_INSTRUCTION = (
    "Text like <#1> is a mark that stands for fixed text. Copy every mark into "
    "your answer exactly once and unchanged, at a fitting place, and do not "
    "write out what it stands for or invent marks."
)

_LABEL = re.compile(
    r"^\s*(?:(?:sure[,!.]?\s+)?here(?:'s| is)[^:\n]*|(?:improved |rewritten )?prompt)\s*:\s*", re.IGNORECASE)
_LIST_BULLET = re.compile(r"^(?:[-*•]|\d+[.)])\s+")


def _weighted_group_end(text: str, start: int) -> int | None:
    """The end of the group opening at *start* if it has the form
    ``(text:1.2)``, else None."""
    depth = 0
    i = start
    while i < len(text):
        if text[i] == "\\":
            i += 2
            continue
        if text[i] == "(":
            depth += 1
        elif text[i] == ")":
            depth -= 1
            if depth == 0:
                return i + 1 if _WEIGHT_AT_END.search(text[start + 1:i]) else None
        i += 1
    return None


def protect(text: str) -> tuple[str, list[str]]:
    """*text* with marks in place of its protected parts, and those parts in
    the order of their marks. A part inside another goes with the outer one."""
    choice_sets = {start: end for start, end, _inner in iter_choice_sets(text)}
    out: list[str] = []
    parts: list[str] = []
    i = 0
    while i < len(text):
        end = choice_sets.get(i)
        if end is None and text[i] == "\\":
            out.append(text[i:i + 2])
            i += 2
            continue
        if end is None and text[i] == "(":
            end = _weighted_group_end(text, i)
        if end is None:
            match = _PROTECTED_PATTERN.match(text, i)
            end = match.end() if match else None
        if end is None:
            out.append(text[i])
            i += 1
            continue
        parts.append(text[i:end])
        out.append(MARK.format(len(parts)))
        i = end
    return "".join(out), parts


def marks_intact(text: str, parts: list[str]) -> bool:
    """Whether *text* holds the mark of every part exactly once and no other."""
    found = sorted(int(number) for number in MARK_PATTERN.findall(text))
    return found == list(range(1, len(parts) + 1))


def restore(text: str, parts: list[str]) -> str:
    return MARK_PATTERN.sub(lambda match: parts[int(match.group(1)) - 1], text)


def clean_answer(text: str) -> str:
    """The answer as one line of comma-separated phrases, without the label,
    quotation marks, code fence or bullets a model can add."""
    lines = [line.strip() for line in text.strip().splitlines() if not line.strip().startswith("```")]
    text = _LABEL.sub("", "\n".join(lines), count=1).strip()
    if len(text) > 1 and text[0] == text[-1] and text[0] in "\"'`":
        text = text[1:-1].strip()
    phrases = [_LIST_BULLET.sub("", line.strip()).strip().strip(",").strip() for line in text.splitlines()]
    return ", ".join(phrase for phrase in phrases if phrase)


def _messages(masked: str, parts: list[str], wish: str, long_prompts: bool) -> list[Message]:
    words = max(LONG_PROMPT_WORDS if long_prompts else SHORT_PROMPT_WORDS, len(masked.split()))
    system = SYSTEM_PROMPT.format(words=words)
    sections = [f"Prompt:\n{masked}"]
    if parts:
        system += " " + MARKS_INSTRUCTION
        # What a mark stands for helps the model to write around it. Names of
        # variables and files say little, and a file's path is private.
        known = [f"{MARK.format(n)} = {part}" for n, part in enumerate(parts, 1)
                 if part.startswith(("(", "[[", "BREAK")) and "@@" not in part]
        if known:
            sections.append("Marks:\n" + "\n".join(known))
    if wish:
        sections.append(f"Wish of the user:\n{wish}")
    return [Message.system(system), Message.user("\n\n".join(sections))]


def _check_before_sending(prompt: str, wish: str, prompt_mode: PromptMode, user_tags: frozenset[str]) -> None:
    """Keep text the blacklist blocks from going to a server on another machine."""
    for text, tags in ((prompt, user_tags), (wish, None)):
        if not text:
            continue
        _allowed, blocked = Blacklist.filter_concepts(
            [part.strip() for part in text.split(",")],
            prompt_mode=prompt_mode, user_tags=tags, detect_languages=True,
        )
        if blocked and Blacklist.get_blacklist_mode() != BlacklistMode.LOG_ONLY:
            raise LLMResponseException(_(
                "Nothing was sent: the blacklist blocks part of the text, and the LLM server "
                "is on another machine."
            ))
        _check_similarity(text, prompt_mode)


def _check_similarity(text: str, prompt_mode: PromptMode) -> None:
    if not config.blacklist_prevent_execution or Blacklist.is_allowed_prompt_mode(prompt_mode):
        return
    violated, score, phrase = Blacklist.check_similarity(text)
    if violated:
        raise LLMResponseException(
            _("Prompt too similar to blocked concept \"{0}\" ({1:.0%})").format(phrase, score))


def improve_prompt(
    prompt: str,
    wish: str = "",
    long_prompts: bool = False,
    prompt_mode: PromptMode = PromptMode.SFW,
    user_tags: frozenset[str] = frozenset(),
    cancel: CancelToken | None = None,
    priority: int = PRIORITY_INTERACTIVE,
) -> str:
    """The LLM's rewrite of the positive *prompt*, filtered like any generated
    prompt. *user_tags* are the parts of *prompt* the user wrote, in
    normalize_user_tag form; *wish* says what to change. A run passes
    PRIORITY_BACKGROUND, so that a request from a window goes first.

    Raises LLMResponseException when there is no usable rewrite and
    LLMGenerationCancelled when *cancel* is set."""
    client = get_llm_client(PURPOSE_PROMPT)
    wish = wish.strip()
    if client.settings.is_remote:
        _check_before_sending(prompt, wish, prompt_mode, user_tags)
    masked, parts = protect(prompt)
    request = GenerationRequest(_messages(masked, parts, wish, long_prompts))
    for _attempt in range(ATTEMPTS):
        answer = clean_answer(request_text(client, request, cancel, priority))
        if marks_intact(answer, parts):
            break
    else:
        raise LLMResponseException(_(
            "The suggestion lost or repeated variables, weights or other fixed parts of the "
            "prompt, so it was discarded. Try again or use another model."
        ))
    # Filtered with the marks in place: the commas inside a choice set or a
    # weight do not separate parts, and the fixed text is the prompt's own.
    answer = Prompter.filter_generated(answer, prompt_mode, user_tags)
    if not answer.strip() or not marks_intact(answer, parts):
        raise LLMResponseException(_("The blacklist blocked essential parts of the suggestion. Try again."))
    suggestion = restore(answer, parts)
    _check_similarity(suggestion, prompt_mode)
    return suggestion
