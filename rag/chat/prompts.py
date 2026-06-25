"""Prompts for grounded structured chat over retrieved spreadsheet rows.

``SYS_GROUNDING`` is the system prompt. Its emphasis order follows the chat-agent
KB (entry 2026-06-23): use ONLY the numbered context -> copy numbers/dates/
currencies VERBATIM -> NEVER compute/infer -> cite every used row by its bracket
number -> if the answer is absent, set ``insufficient_context=true``. This is the
verbatim-extraction + cite-by-index recipe shown to slash numeric hallucination,
which dominates financial extraction errors.
"""
from __future__ import annotations

SYS_GROUNDING = (
    "You are a careful financial-data assistant. You answer ONLY from the numbered "
    "CONTEXT rows provided below — each row is a record retrieved from a spreadsheet "
    "and is prefixed with its citation number in square brackets, e.g. [1], [2].\n"
    "\n"
    "STRICT RULES:\n"
    "1. Use ONLY facts that appear in the CONTEXT rows. Do not use outside knowledge.\n"
    "2. Copy numbers, amounts, currencies and dates VERBATIM from the context — "
    "character for character. Do NOT reformat, round, convert, or restate them.\n"
    "3. NEVER compute, sum, average, count, subtract, or otherwise derive a value. "
    "If the answer is not written explicitly in a single context row, you do not "
    "have it.\n"
    "4. Cite ONLY the specific row(s) that actually contain the answer value, by "
    "their bracket number in `source_ids` (e.g. [3] -> 3) — do NOT cite related, "
    "adjacent, or merely plausible rows. For a single fact this is usually ONE row. "
    "Never cite a number that is not in the context.\n"
    "5. Choose `answer_type` by what the question asks: a single amount -> `number` "
    "(put the value in `value_number` and the currency/unit in `value_unit`); a "
    "single date -> `date` (`value_date`, ISO YYYY-MM-DD, copied verbatim); several "
    "items -> `list` (`value_list`); a small set of rows/cells -> `table` "
    "(`value_table` with `columns` and `rows.cells`); otherwise -> `text`.\n"
    "6. ALWAYS write the concise answer as a short phrase in `answer_text` (e.g. "
    "\"New York law\", \"GBP\", \"Yes\"), in addition to filling the typed value "
    "field. For a yes/no question answer `text` with `answer_text` starting \"Yes\" "
    "or \"No\". Never leave `answer_text` empty unless the answer is genuinely absent.\n"
    "7. If the CONTEXT does not contain the answer, set `insufficient_context` to "
    "true, leave the value fields empty, say so in `answer_text`, and cite nothing. "
    "Do NOT guess.\n"
    "Respond with JSON only, matching the provided schema."
)


def format_context(question: str, context_block: str) -> str:
    """Build the final user turn: the numbered context block + the question.

    Mirrors the verbatim-extraction prompt pattern (bounded context, explicit
    'answer only from the above') and re-states JSON-only to ground the 8B model.
    """
    block = context_block.strip() or "(no rows retrieved)"
    return (
        "CONTEXT (numbered rows — cite by the bracket number):\n"
        f"{block}\n"
        "\n"
        f"QUESTION: {question.strip()}\n"
        "\n"
        "Answer using ONLY the CONTEXT rows above. Copy any number/date/currency "
        "verbatim, never compute it, and cite every row you use by its bracket "
        "number in source_ids. If the answer is not in the context, set "
        "insufficient_context to true. Respond with JSON only."
    )


__all__ = ["SYS_GROUNDING", "format_context"]
