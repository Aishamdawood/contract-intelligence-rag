# Contract Intelligence Pipeline (RAG)

![CI](https://github.com/Aishamdawood/contract-intelligence-rag/actions/workflows/ci.yml/badge.svg)
**[Live demo](https://aishamdawood.github.io/contract-intelligence-rag/)** · Python 3.10+ · MIT

Ask questions of contracts, change orders, and claims, such as **"which clauses expose us to delay
claims?"**, and get answers that **cite the clause they came from**, **respect who is allowed to see
what**, **abstain when the documents do not contain the answer**, and come with **measured retrieval
quality**.

> **Data and scope note:** all documents are **synthetic**, generated from templates written for this
> project (13 documents, 105 clause-level chunks). Answers are **extractive**: no language model is
> called. The repo includes a grounded prompt builder so a generator can be plugged in, but that part
> is not exercised or tested here. Metrics describe this synthetic corpus, not real contracts.

## What it does

1. **Clause-level chunking with metadata.** Each clause, change-order section, and claim section is a
   chunk with its document, section, type, project, and classification.
2. **Hybrid retrieval.** **BM25** (exact keywords) and **LSA** (latent semantic analysis: TF-IDF plus a
   truncated SVD, so "time extension" can match "extension of time") are combined with **reciprocal
   rank fusion**.
3. **Access control before ranking.** Users have a role (clearance) and project scope. Chunks they may
   not read are removed *before* scoring, and index statistics (document frequencies, the LSA basis)
   are computed only over readable chunks, so restricted text cannot leak through scores, citations,
   or statistics.
4. **Cited answers and abstention.** Passages are cited as `[C-03 §7]`. If most of a question's terms
   do not appear in the readable documents, the answer says it cannot find it.
5. **A delay-claim exposure classifier** that reads only the clause text (never the labels) and flags
   clauses that give a contractor time or cost relief.
6. **An audit log** of who asked what and what was returned.
7. **An evaluation framework** with retrieval metrics, an access-control leak test, an abstention
   check, and classifier accuracy.

## Architecture

```mermaid
flowchart LR
  D[Documents<br/>contracts, change orders, claims] --> C[Clause chunking<br/>type, project, classification]
  U[User<br/>role, clearance, projects] --> F[Access filter<br/>before any scoring]
  C --> F
  F --> I[Hybrid index<br/>BM25 + LSA, RRF fusion]
  I --> A[Cited answer or abstain]
  I --> L[Audit log]
  A --> E[Evaluation<br/>recall, MRR, leaks]
```

## Technology

| Technology | Used for |
|---|---|
| **Python 3.10+ and NumPy** | The whole pipeline, with one dependency |
| **BM25 (lexical search)** | Exact-term matching with length normalisation (k1 = 1.5, b = 0.75), implemented from scratch |
| **LSA (latent semantic analysis)** | TF-IDF with sublinear term frequency, row normalisation, and a 24-dimension SVD basis; cosine similarity in the latent space. A lightweight stand-in for neural embeddings that needs no model download |
| **Reciprocal rank fusion** | Combines the BM25 and LSA rankings without having to calibrate their score scales |
| **Role- and project-based access control** | Clearance (viewer, analyst, counsel) times classification (public, internal, confidential) plus project scoping |
| **Grounded prompt builder** | `build_prompt` produces a cite-only prompt from permitted passages, for plugging in an LLM generator |
| **pytest + ruff** | 29 tests: tokenisation, corpus labels, access policy, ranking, per-user index statistics, abstention, citations, classifier examples, retrieval floors, and a leak test |
| **GitHub Actions** | Lint and tests on Python 3.10 to 3.12 for every push |
| **Vanilla JS** | A demo with a BM25 implementation checked against Python on 28 user and query pairs |

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

contractintel build                                          # generate the synthetic corpus
contractintel ask --q "Which clauses expose us to delay claims?" --user analyst_alpha
contractintel search --q "liquidated damages rate for late completion" --user counsel
contractintel eval                                           # metrics, leak test, classifier accuracy
```

### An exposure question, asked by an analyst scoped to one project

```text
8 clauses expose the Owner to delay claims:
- [C-02 §4] Access to Site: The Owner shall give the Contractor access to the Site within 30 days of the Commencement Date. Late access is an Owner Delay and the Contractor may recover its resulting costs. (exposure: high)
- [C-02 §3] Owner Delay: Any act, omission or breach by the Owner that delays the Works is an Owner Delay and entitles the Contractor to additional time but not to additional cost. (exposure: medium)
- [C-02 §6] Design Review: Design documents shall be returned by the Owner with comments within 14 days of receipt. If the Owner exceeds this period, the excess is an Owner Delay. (exposure: medium)
- [C-06 §2] Extension of Time: Where a Relief Event delays Completion, the Completion Date shall be adjusted by a fair and reasonable period, if the Contractor submits a notice within 21 days. No additional payment is due for any
- [C-02 §2] Extension of Time: A time extension shall be granted for delays beyond the Contractor's control upon written notice given not later than 21 days after the cause arises. No additional payment is due for any extension. 
- [C-02 §5] Owner-Supplied Items: Owner-supplied materials are to be delivered in accordance with the Schedule. Late delivery entitles the Contractor to an extension of time only. (exposure: medium)
- [C-06 §4] Access to Site: Site access is an Owner obligation to be fulfilled within 7 days of the Commencement Date. Late access entitles the Contractor to an extension of time only. (exposure: medium)
- [C-06 §7] Changes: The Owner may instruct changes to the Works. Each change order shall state its effect on price and on the Completion Date. (exposure: medium)

[audit] analyst_alpha saw 31 readable chunks
```

### Ranked passages for a lookup question

```text
 1. 0.033  [C-01 §8] Delay Damages: If the Contractor fails to achieve Completion by the Completion Date it shall pay delay damages of 0.05% of th
 2. 0.032  [C-02 §8] Delay Damages: Liquidated damages for late completion accrue at 0.05% of the Contract Price for each day of delay up to a max
 3. 0.032  [C-04 §8] Delay Damages: If the Contractor fails to achieve Completion by the Completion Date it shall pay delay damages of 0.2% of the
 4. 0.031  [C-06 §8] Delay Damages: If the Contractor fails to achieve Completion by the Completion Date it shall pay delay damages of 0.2% of the
 5. 0.030  [C-05 §8] Delay Damages: The Contractor shall pay the Owner a daily delay penalty of 0.05% of the Contract Price, not exceeding 10% in
```

### An unanswerable question

```text
I can't find this in the documents you have access to.
```

## Evaluation (counsel view, 105 chunks, 13 questions with known relevant clauses)

| Method | Precision@5 | Recall@10 | MRR | nDCG@10 |
|---|---:|---:|---:|---:|
| BM25 | 69% | 77% | 0.79 | 0.75 |
| LSA | 71% | 78% | 0.86 | 0.76 |
| Hybrid (RRF) | 72% | 77% | 0.82 | 0.75 |

- **The three methods are within a few points of each other** on this small, template-generated
  corpus, because the phrasing varies only across three variants per clause. Hybrid is not clearly
  better here, and I would expect more separation on real, messier contracts. Measuring is the point:
  the harness makes the comparison repeatable when the corpus changes.
- **Access control:** 2,522 retrieved results checked across 4 users, 14 questions, and 3 methods, with
  **0 restricted chunks surfaced** in results, answers, or citations.
- **Abstention:** the unanswerable question is refused for every user.
- **Exposure classifier:** matches the generator's labels on 91.7% of 84 contract clauses, with 100%
  precision and 93.9% recall on the medium and high exposure class. It is a rule-based heuristic.
- Precision@5 is capped when a question has fewer than five relevant clauses.

## Using your own documents

Build chunks as dictionaries with `id, doc, section, title, text, classification, project` (and
optionally `type` and `exposure` for evaluation), put them under `chunks` in a corpus JSON, and point
`--data` at it. For real contracts, split on clause headings, keep section numbers for citations, and
write a gold question set with known relevant clauses before trusting any score.

## Project layout

```text
src/contractintel/  corpus.py (synthetic documents), textproc.py, index.py (BM25, LSA, RRF),
                    access.py, answer.py, evaluate.py, cli.py
tests/              text and corpus and access, index and answers, evaluation and CLI
data/               synthetic corpus and evaluation results
docs/               index.html (front page + demo), architecture.md
```

## Live demo (GitHub Pages)

In the repository settings choose **Pages**, then **Deploy from a branch**, branch `main`, folder
`/docs`. The page appears at `https://aishamdawood.github.io/contract-intelligence-rag/`.

## Limitations and roadmap

- Synthetic, templated text. Real contracts have cross-references, defined terms, and amendments.
- LSA is a classical semantic model; neural embeddings and a cross-encoder reranker would likely help
  on real data.
- Extractive answers only. Planned: an LLM generator behind the existing prompt builder, with a
  faithfulness check that every claim maps to a cited passage.
- Planned: PDF ingestion, defined-term resolution, and amendment-aware retrieval.

## License

MIT
