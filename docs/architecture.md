# Architecture and method

```mermaid
flowchart LR
  D[Documents] --> C[Clause chunking]
  U[User] --> F[Access filter]
  C --> F
  F --> I[Hybrid index]
  I --> A[Cited answer or abstain]
  I --> L[Audit log]
  A --> E[Evaluation]
```

## Pipeline

1. **Chunking** (`corpus.py`): one chunk per clause or section, with `doc`, `section`, `type`,
   `project`, `classification`, and (for evaluation only) the generator's `exposure` label.
2. **Access** (`access.py`): `can_read` requires clearance for the classification and membership of the
   project. Public items are open to all.
3. **Views** (`index.py`): `Index.view(allowed)` builds a `View` over readable chunks only, with its own
   vocabulary, IDF, BM25 statistics, and LSA basis, cached per access set.
4. **Ranking**: BM25 and LSA each rank the view; reciprocal rank fusion sums `1 / (60 + rank)`.
5. **Answering** (`answer.py`): abstain when under half of the question's terms appear in the readable
   vocabulary. Exposure questions classify the top 60 passages from text alone and list the medium and
   high ones. Other questions return the top three passages. Every answer carries its citations.
6. **Evaluation** (`evaluate.py`): Precision@5, Recall@10, MRR, and nDCG@10 against known relevant
   clauses; a leak test that runs every question as every user and counts restricted chunks in results,
   answers, and citations; an abstention check; classifier accuracy against the generator's labels.

## Design decisions

- **Filter, then rank.** Post-filtering would let restricted documents influence scores and leave
  gaps in result lists. Per-view statistics also stop document frequencies leaking information.
- **Classical models first.** BM25 and LSA are transparent, fast, and need no model download, which
  makes the evaluation harness the interesting part. They can be swapped for neural retrievers.
- **Abstain by default.** A system that cannot say "not found" will make things up.

## Known limitations

See the README.
