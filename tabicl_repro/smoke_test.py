"""Sprint 0 smoke test: validate the env + released TabICLv2 weights end-to-end.

Imports the core stack, then fits TabICLClassifier on a small dataset and predicts,
confirming: imports OK, CUDA visible, v2 checkpoint downloads & loads, fit/predict works.
"""
import sys


def main() -> int:
    import torch
    print("torch", torch.__version__, "cuda_available", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("gpu", torch.cuda.get_device_name(0))

    # Validate the RAG stack imports too (Sprint 0 dependency gate).
    import pandas, sklearn, lancedb, sentence_transformers, fastapi, skrub  # noqa: F401
    print("rag_stack_imports OK")

    import numpy as np
    from sklearn.datasets import load_breast_cancer
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score
    from tabicl import TabICLClassifier

    X, y = load_breast_cancer(return_X_y=True)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    clf = TabICLClassifier(device=device)
    clf.fit(Xtr, ytr)
    pred = clf.predict(Xte)
    acc = accuracy_score(yte, pred)
    print(f"TabICLv2 breast_cancer holdout accuracy = {acc:.4f} (device={device})")
    assert acc > 0.90, f"unexpectedly low accuracy {acc}"
    print("SMOKE_TEST_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
