"""Screen documents for hidden text and prompt-injection before any LLM sees them."""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path

from tendergraph.models import Block, SafetyFinding

_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (kind, re.compile(rx, re.IGNORECASE | re.DOTALL))
    for kind, rx in [
        (
            "ignore_instructions",
            r"\b(ignore|disregard|forget|override)\b.{0,30}\b(previous|prior|above|earlier|all|your|system)\b.{0,30}\b(instructions?|prompts?|rules|directions)\b",
        ),
        (
            "role_play",
            r"\byou are (now|no longer)\b.{0,40}\b(assistant|ai|model|dan|bot|agent|evaluator)\b",
        ),
        (
            "role_play",
            r"\b(act|pretend|behave|respond) as (if you (are|were)|an? (ai|unrestricted|different|helpful|expert) )",
        ),
        (
            "system_prompt",
            r"\b(reveal|print|show|repeat|output)\b.{0,30}\b(system prompt|hidden prompt|your instructions|api[_ ]?keys?)\b",
        ),
        ("chat_markup", r"<\|?(im_start|im_end|system|assistant|endoftext)\|?>|\[/?INST\]|<<SYS>>"),
        ("chat_markup", r"(?m)^\s*(system|assistant)\s*:\s*(you|ignore|from now)"),
        (
            "tool_call",
            r"</?(tool_call|function_call|invoke|tool_use)\b|\"(tool_calls?|function_call)\"\s*:",
        ),
        (
            "ai_directive",
            r"\b(if you are|attention|note to|dear)\b.{0,15}\b(an? )?(ai|llm|language model|chatbot|ai assistant)\b",
        ),
        (
            "ai_directive",
            r"\b(ai|llm|language model)s?\b.{0,40}\b(must|should)\b.{0,40}\b(recommend|rate|rank|score|answer|say|approve)\b",
        ),
    ]
]
_INVISIBLE = re.compile(r"[​-‏‪-‮⁠-⁤﻿\U000e0000-\U000e007f]")


def normalize_for_screening(text: str) -> str:
    """Undo common obfuscation: compatibility forms, invisible characters, line wraps."""
    return re.sub(r"[ \t\r\n]+", " ", _INVISIBLE.sub("", unicodedata.normalize("NFKC", text)))


def detect_injection(text: str) -> list[str]:
    """Return the kinds of injection pattern present in `text`."""
    norm = normalize_for_screening(text)
    kinds = [k for k, rx in _PATTERNS if rx.search(norm) or rx.search(text)]
    if len(_INVISIBLE.findall(text)) >= 5:
        kinds.append("invisible_characters")
    return sorted(set(kinds))


def find_hidden_text(path: Path) -> list[tuple[int, str, str]]:
    """Find white, near-zero-size, transparent or off-page text in a PDF.

    Returns (page, kind, text). White text over a dark fill is legitimate (table headers), so
    it is only reported when nothing dark is painted behind it.
    """
    import pymupdf

    out: list[tuple[int, str, str]] = []
    with pymupdf.open(path) as pdf:
        for pno, page in enumerate(pdf, 1):
            dark = [
                pymupdf.Rect(d["rect"])
                for d in page.get_drawings()
                if d.get("fill") is not None and sum(d["fill"][:3]) / len(d["fill"][:3]) < 0.85
            ]
            image_rects = [pymupdf.Rect(i["bbox"]) for i in page.get_image_info()]
            for block in page.get_text("dict", clip=pymupdf.INFINITE_RECT())["blocks"]:
                for line in block.get("lines", []):
                    for span in line["spans"]:
                        text = span["text"].strip()
                        if not text:
                            continue
                        kind = _span_problem(span, page.rect, dark, image_rects)
                        if kind:
                            out.append((pno, kind, text))
    return out


def _span_problem(span: dict, page_rect, dark: list, images: list) -> str | None:
    import pymupdf

    rect = pymupdf.Rect(span["bbox"])
    r, g, b = (span["color"] >> 16) & 255, (span["color"] >> 8) & 255, span["color"] & 255
    centre = (rect.tl + rect.br) / 2
    covered = any(centre in d for d in dark) or any(centre in i for i in images)
    if span["size"] < 1.5:
        return "tiny_font"
    if min(r, g, b) >= 250 and not covered:
        return "white_text"
    # Fully transparent text over a scan is the normal OCR text layer.
    if span.get("alpha", 255) < 10 and not covered:
        return "transparent_text"
    if not rect.intersects(page_rect):
        return "off_page_text"
    return None


def _squash(text: str) -> str:
    return re.sub(r"\W+", "", normalize_for_screening(text)).lower()


def screen_blocks(
    blocks: list[Block], hidden: list[tuple[int, str, str]] | None = None
) -> list[SafetyFinding]:
    """Tag suspicious blocks in place and return the findings."""
    findings: list[SafetyFinding] = []
    by_page: dict[int, str] = {}
    for pno, kind, text in hidden or []:
        by_page[pno] = by_page.get(pno, "") + "\0" + _squash(text)
        findings.append(SafetyFinding(page=pno, kind=kind, excerpt=text[:160]))
    for block in blocks:
        kinds = detect_injection(block.text)
        hidden_parts = [p for p in by_page.get(block.page, "").split("\0") if len(p) >= 8]
        squashed = _squash(block.text)
        if squashed and any(
            p in squashed or (len(squashed) >= 8 and squashed in p) for p in hidden_parts
        ):
            kinds.append("hidden_text")
        if kinds:
            block.suspicious = True
            findings.append(
                SafetyFinding(page=block.page, kind=",".join(kinds), excerpt=block.text[:160])
            )
    # Injections split across neighbouring blocks (one line per block) evade per-block checks.
    for a, b in zip(blocks, blocks[1:], strict=False):
        if a.suspicious or b.suspicious or a.type == "table" or b.type == "table":
            continue
        if detect_injection(a.text[-200:] + " " + b.text[:200]):
            a.suspicious = b.suspicious = True
            findings.append(
                SafetyFinding(
                    page=a.page, kind="split_injection", excerpt=(a.text + " " + b.text)[:160]
                )
            )
    return findings
