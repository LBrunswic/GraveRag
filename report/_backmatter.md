# Conclusion

TabCL turns a fast-moving tabular foundation model into a working, fully-local retrieval
product and an honest method demo. With the *released* TabICLv2 weights we reproduce the
direction of the paper's headline claim (best average rank on a defensible OpenML subset) and
characterise its zero-shot behaviour on a real, test-only suite of 36 datasets, where it
attains a mean primary score of 0.869 but degrades on minority classes under imbalance. Our
own from-scratch models — trained on synthetic priors at a fraction of SOTA scale — show that
held-out accuracy **does** scale with parameter count (a statistically significant,
**monotone** smallest-to-largest gain at a fixed step/prior budget), and remain
well below the released anchor as expected for a method demo.

On the retrieval side, the locked ablation shows the **structured pre-filters plus the
dense/BM25 hybrid carry essentially all of the quality**, while the TabICL within-table
row-embedding channel washes out and is therefore off by default but retained as an ablatable
toggle. The architecture's value for retrieval is the *representation* — a permutation-aware,
distribution-aware row embedding — rather than a cross-table similarity signal, which its
context-dependent construction does not support.

The implementation choices that make this work — the factorised column→row→ICL pipeline, the
set-attention that gives row-permutation invariance, the CLS-token row embedding, and the
deliberately conservative text serialization — are documented above so the system can be
reproduced and extended.

# References

1. SODA/Inria. *TabICLv2: A better, faster, scalable, and open tabular foundation model.*
   arXiv:2602.11139, 2026.
2. J. Lee, Y. Lee, J. Kim, A. R. Kosiorek, S. Choi, Y. W. Teh. *Set Transformer: A Framework for
   Attention-based Permutation-Invariant Neural Networks.* ICML 2019.
3. J. Su, Y. Lu, S. Pan, A. Murtadha, B. Wen, Y. Liu. *RoFormer: Enhanced Transformer with Rotary
   Position Embedding.* arXiv:2104.09864, 2021.
4. N. Hollmann, S. Müller, K. Eggensperger, F. Hutter. *TabPFN: A Transformer That Solves Small
   Tabular Classification Problems in a Second.* ICLR 2023 (and the Nature 2025 follow-up).
5. *Task-agnostic tabular embeddings from tabular foundation models.* arXiv:2511.14276, 2025.
6. G. V. Cormack, C. L. A. Clarke, S. Büttcher. *Reciprocal Rank Fusion Outperforms Condorcet and
   Individual Rank Learning Methods.* SIGIR 2009.
