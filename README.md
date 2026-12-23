# kindred

**Cross-domain taste-graph recommender with a grounding gate for LLM-written explanations, fed by a deterministic data pipeline.**

`kindred` is a from-scratch, open-source mirror of the LLM-driven personalization
stack described in the Qloo *LLM-Driven Personalization ML Engineer (RAG)* role:
a recommender that links taste across **film, music, and books**, grounds every
recommendation in an explicit **taste graph**, and lets an LLM explain
recommendations without being allowed to invent them.

**What is not connected yet.** No real language model: a deterministic template and
scripted test clients stand in for one, behind the same interface. And vector
search is built and measured, but the recommender does not use it, because it
scores all 180 items directly. The default data is synthetic.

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
| 2 | Embeddings: SVD factors. Vector search: exact + LSH ANN with a recall measure | ✅ built (search not used by the recommender) |
| 3 | Recommendation core (hybrid CF + graph + popularity) + leave-last-out eval with graph ablation | ✅ built |
| 4 | LLM personalization layer: provider-agnostic client, graph-grounded retrieval, grounding gate, template fallback | ✅ built (no provider connected) |
| 5 | Conversational agent: multi-turn taste refinement, pinned-preference memory, one-recovery-attempt tool orchestration | ✅ built |
| 6 | Evaluation harness: baselines, graph ablation, many-seed check, plus LLM-as-judge faithfulness with Cohen's kappa | ✅ built |
| 7 | FastAPI online serving: cached deps, latency budget, benchmark | ✅ built |

All eight phases are built and included in this repository.

---

## Quickstart

```bash
pip install -e ".[dev,serve]"   # serve adds uvicorn

# Build the lake + warehouse from deterministic sources
kindred pipeline

# Build the taste graph and print a summary
kindred graph

# Top-k recommendations for a user (cross-domain, each tagged with its signal)
kindred recommend --user 0 -k 8

# Leave-last-out evaluation: two baselines, graph off, graph on
kindred eval

# The same, pooled over 50 generated worlds (one world is only 29 test users)
kindred eval --seeds 50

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
synthetic data the cached service answers in one or two milliseconds against a
150 ms budget, without a language model. On MovieLens small (9,724 rated films) the
median was about 50 ms on a four-core cloud machine. `kindred benchmark` measures
yours. `serve/app.py` is a thin FastAPI adapter tested via `TestClient` with no
network.

**Grounding gate.** In `kindred explain`, the recommender is the sole source of
*what* to recommend; the LLM only phrases *how*. The model is shown only the
whitelisted candidates and its output is passed through a gate
(`llm/grounding.py`) that rejects the entire response if an id is off the
whitelist, if an item is left out, or if a blurb is too long or names a different
catalogue item. A rejected response is asked for once more, with the reason, and then
the template writes the text, so the user still gets the list. Each item says whether
that happened (`fallback`). The gate does not judge whether a sentence about the right
item is *true*; that is what `kindred judge` is for. The judge's own answer is checked
too: one that cannot be read is an error, never a score.

**Headline result** (`kindred eval --seeds 300`): over 300 synthetic worlds, adding
the taste graph lifts recall@10 from **0.67 to 0.78**, and it helps in 275 of them.
Two limits belong next to that number. A one-line rule, "popular items in the
user's favourite genre", scores **0.89**, because the generator gives each user one
favourite genre. And on real ratings (MovieLens small) the graph does **not** help:
29 hits against 33. Full numbers in [`docs/EVAL_REPORT.md`](docs/EVAL_REPORT.md).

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

The same checks as `campaign-copilot`, run by CI on pull requests and on pushes to `main`:

```bash
ruff check src tests   # lint
mypy                   # strict type-checking, zero errors
pytest                 # 178 tests, coverage gate at 85% (currently ~96%)
```

Design principles carried throughout:

- **Failures are loud.** Data-quality gates raise and abort rather than warn and
  continue. An unknown source or domain stops the run too.
- **Determinism is a requirement, not a nicety.** Given a seed, every parquet
  shard is byte-stable and every sort has a tie-break, so the eval prints the same
  numbers on every machine. (The DuckDB file itself differs between runs; its
  contents do not.)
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
  llm/                 # client, grounded context, grounding gate, intent, agent, memory, judge
  serve/               # cached service + latency budget, FastAPI app
dags/kindred_dag.py    # Airflow DAG delegating to the same pipeline functions
docs/                  # data contract, graph schema, eval report
tests/                 # pytest suite (unit + end-to-end)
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
  A misspelt source or a missing folder stops the run; it never falls back to
  synthetic data.
- **Lake** — point `KINDRED_LAKE` at a folder where the S3/MinIO bucket is mounted.
  An `s3://` URL would need a new `LakeStore`.
- **Warehouse** — DuckDB reads the same parquet globs Spark/Trino would.
- **Graph** — the NetworkX node/edge model maps 1:1 onto Neo4j.
- **Language model** — write an adapter with one method, `complete(system, user)`,
  that raises `LLMClientError` when the provider fails.

## Known limits

- New ratings are picked up only when the service restarts.
- SVD builds the full user-by-item grid in memory, which fits MovieLens small and
  not MovieLens 25M.
- The chat reads intent with rules. They handle common negations and mixed
  sentences, not sarcasm or paraphrase. Where they cannot tell, they aim to do
  nothing rather than the opposite of what was asked.
- The gate cannot spot an invented title that is not in the catalogue, or a false
  statement about a real one. It can refuse a good sentence when a title is also an
  ordinary word at the start of a sentence, such as "It".
- A noir film never leads to a noir book: ten links per item are kept, and in this
  data the ten closest are always films and songs.
