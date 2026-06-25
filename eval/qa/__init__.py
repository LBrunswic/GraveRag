"""Agentic QA test dataset + programmatic reward for the TabCL grounded chatbot.

This package builds a **verifiable** extraction-QA benchmark whose gold answers and
gold source rows are *computed from the canonicalized corpus* (never hallucinated):

  * ``schema``   — ``QAItem`` (one benchmark question) + ``RewardResult``.
  * ``intents``  — the template library: ``predicate(fields, family) -> bool`` plus the
    four extraction ops (``lookup_field`` / ``list_field`` / ``cell_table`` /
    ``free_text_lookup``). **No aggregates** (no sum/count/mean/argmax/min-max).
  * ``execute``  — load the corpus, ``corpus_hash``, enumerate template instances and
    derive gold answer + ``gold_source_uids`` by construction, with keep-gates.
  * ``generate`` — generate -> execute -> verify -> the LLM only *phrases* the question;
    writes ``dataset.jsonl`` (gold is corpus-derived, never the LLM's).
  * ``reward``   — typed scorers + source P/R/F1 + ``combined_reward`` + ``grounded_correct``.
  * ``score``    — run the ``/chat`` contract over the set and aggregate (+ MLflow).
"""
