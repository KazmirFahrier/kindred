# kindred

**Cross-domain taste-graph recommender that grounds an LLM in a knowledge graph + vector search, fed by a deterministic data pipeline.**

`kindred` is a from-scratch, open-source mirror of the LLM-driven personalization
stack described in the Qloo *LLM-Driven Personalization ML Engineer (RAG)* role:
a recommender that links taste across **film, music, and books**, grounds every
recommendation in an explicit **taste graph**, and (in later phases) lets an LLM
explain recommendations without being allowed to invent them.

It is deliberately the *orthogonal* half of my existing `campaign-copilot`
project: where that one owns RAG, agents, and evaluation in a marketing-analytics
domain, `kindred` owns **recommendation systems, knowledge-graph grounding, and
large-scale data pipelines**. Together they cover the full JD without overlap.

---

## Status

| Phase | Scope | State |
|-------|-------|-------|
| 0 | Data pipeline + DuckDB warehouse (Airflow-orchestrated, Spark-portable transforms, S3/MinIO-style partitioned lake) | ✅ built |
| 1 | Taste graph: cross-domain entity resolution, bridges, related-item queries | ✅ built |
| 2 | Embeddings + vector search: SVD factors, exact + LSH ANN, recall benchmark | ✅ built |
| 3 | Recommendation core (hybrid CF + graph + popularity) + leave-last-out eval with graph ablation | ✅ built |
| 4 | LLM personalization layer: provider-agnostic client, graph-grounded retrieval, grounding gate blocking off-whitelist items | ✅ built |
| 5 | Conversational agent: multi-turn taste refinement, pinned-preference memory, one-recovery-attempt tool orchestration | ✅ built |
| 6 | Evaluation harness + graph ablation, plus LLM-as-judge faithfulness with Cohen's kappa | ✅ built |
| 7 | FastAPI online serving: cached deps, latency budget, benchmark | ✅ built |

All seven phases built. Full plan: [`../kindred_project_plan.md`](../kindred_project_plan.md).

---

## Quickstart

```bash
pip install -e ".[dev]"

# Build the lake + warehouse from deterministic sources
kindred pipeline

# Build the taste graph and print a summary
kindred graph

# Top-k recommendations for a user (cross-domain, each tagged with its signal)
kindred recommend --user 0 -k 8

# Leave-last-out evaluation with the graph on/off ablation
kindred eval

# Grounded, LLM-phrased recommendations (runs offline via a deterministic client)
kindred explain --user 0 -k 5

# Multi-turn conversational refinement demo ("more noir", "less comedy", ...)
kindred chat

# Score explanation faithfulness (LLM judge vs deterministic oracle, Cohen's kappa)
kindred judge --user 0 -k 6

# Serving latency benchmark against the budget (cached deps)
kindred benchmark --user 0 --runs 20

# Run the API:  uvicorn kindred.serve.app:create_app --factory
```

**Serving.** `serve/service.py` builds the expensive objects (SVD factors, graph,
maps) once and reuses them; each call is timed and flagged `over_budget`. On the
synthetic data the cached service answers `recommend` in ~0.6 ms and `explain` in
~0.8 ms against a 150 ms budget. `serve/app.py` is a thin FastAPI adapter tested
via `TestClient` with no network.

**Grounding gate.** In `kindred explain`, the recommender is the sole source of
*what* to recommend; the LLM only phrases *how*. The model is shown only the
whitelisted candidates and its output is passed through a gate
(`llm/grounding.py`) that rejects the entire response if it references any item
off the whitelist — a hallucinated recommendation is a correctness failure, so
it fails loudly rather than reaching the user.

**Headline result** (`kindred eval`): adding the taste graph lifts recall@10 by
**+18%** and NDCG@10 by **+21%** on held-out data — a measured delta, not a
claim. Full numbers in [`docs/EVAL_REPORT.md`](docs/EVAL_REPORT.md).

Example output:

```
pipeline complete — warehouse row counts:
  entities                      180
  users                         120
  interactions                 3000
  item_popularity               180
  user_genre_affinity           696

taste graph built:
  nodes                         215
  edges                         360
  cross_domain_bridges            6
```

## Quality bar

Everything is production-grade from the first commit — the same standard as
`campaign-copilot`:

```bash
ruff check src tests   # lint
mypy                   # strict type-checking, zero errors
pytest                 # 19 tests, coverage gate at 85% (currently ~97%)
```

Design principles carried throughout:

- **Failures are loud.** Data-quality gates raise and abort rather than warn and
  continue; there is no path that lets bad data reach a recommendation.
- **Determinism is a requirement, not a nicety.** Given a seed, every parquet
  shard is byte-stable, so the (upcoming) eval harness measures the system, not
  noise.
- **One implementation per behaviour.** The Airflow DAG, the local runner, and
  the tests all call the same library functions.

## Layout

```
src/kindred/
  config.py            # env read at instantiation time, never import time
  data/                # canonical schema + deterministic multi-domain sources
  pipeline/            # lake (parquet), quality gates, ETL, warehouse, runner
  graph/               # taste-graph build, cross-domain bridges, related-items
  embeddings/          # SVD factorization + exact/LSH vector search
  recommend/           # hybrid recommender, metrics, leave-last-out eval
  llm/                 # client, grounded context, grounding gate, agent, memory, judge
  serve/               # cached service + latency budget, FastAPI app
dags/kindred_dag.py    # Airflow DAG delegating to the same pipeline functions
docs/                  # data contract, graph schema, eval report
tests/                 # pytest suite (unit + end-to-end), 57 tests
```

## Swapping in real infrastructure

Nothing downstream knows which backend is live:

- **Sources** — `data/ingest.py` already dispatches on `KINDRED_SOURCE`:
  `synthetic` (default), `csv` (drop canonical `entities/users/interactions.csv`
  in `KINDRED_DATA_DIR`), or `movielens` (parses `movies.csv` + `ratings.csv`).
  Use real data with, e.g.:
  ```bash
  KINDRED_SOURCE=movielens KINDRED_DATA_DIR=./ml-latest-small kindred pipeline
  ```
- **Lake** — point `LakeStore(root)` at an S3/MinIO mount (or an `s3fs` path).
- **Warehouse** — DuckDB reads the same parquet globs Spark/Trino would.
- **Graph** — the NetworkX node/edge model maps 1:1 onto Neo4j.
