# Evaluation report

Reproduce with:

```bash
kindred eval
```

## Protocol

**Leave-last-out.** For each user, the most recent (`ts`) interaction with a
rating ≥ 4.0 is held out as the single relevant test item. The recommender is
trained on *everything else* and asked to rank the held-out item back into its
top-k. Training on a strict subset is deliberate: scoring on data the model saw
would measure memorisation, not recommendation.

`k = 10`, seed `1729`, synthetic sources (`generate_sources`). Numbers are stable
across runs because every upstream stage is deterministic.

**Caveat (AUDIT.md L3):** recall is a lower bound. A held-out item that appears
nowhere in train is absent from the factorization and structurally
unrecommendable. On this seed there are **0** such items, so the numbers below are
valid; on sparser real data a production eval should report that count alongside
recall.

## Baseline — does the model beat "just recommend popular items"?

| model | recall@10 | ndcg@10 |
|-------|----------:|--------:|
| naive most-popular | 0.0426 | 0.0295 |
| hybrid (graph off) | 0.2340 | 0.1353 |
| hybrid (graph on) | **0.2766** | **0.1637** |

Collaborative filtering beats a pure-popularity baseline by **5.5×** on recall —
the recommender learns real preference structure, it is not popularity in
disguise. Reproduce the baseline row alongside `kindred eval`.

## Ablation — taste graph on vs. off

Identical splits; the only difference is whether graph signals contribute to
ranking.

| variant | users | recall@10 | ndcg@10 | coverage | diversity |
|---------|------:|----------:|--------:|---------:|----------:|
| graph_on  | 47 | **0.2766** | **0.1637** | 0.8111 | 0.5957 |
| graph_off | 47 | 0.2340 | 0.1353 | 0.8056 | 0.6147 |

**Result:** adding the taste graph improves recall@10 by **+18.2%** relative
(0.2340 → 0.2766) and NDCG@10 by **+21.0%** relative (0.1353 → 0.1637). The
graph's contribution is a *measured delta on held-out data*, not an assertion —
which is the point of shipping the ablation rather than a single number.

Coverage stays high (~0.81 of the catalogue appears across recommendation lists)
and intra-list diversity stays ~0.6, i.e. roughly 60% of adjacent recommended
pairs cross domains — the cross-domain behaviour the project is built to produce.

## Metric definitions

- **recall@k** — fraction of held-out relevant items in the top-k.
- **ndcg@k** — rank-discounted gain with binary relevance, normalised to [0, 1].
- **coverage** — share of the catalogue recommended to at least one user.
- **diversity** — share of adjacent top-k pairs that cross domains.

All four are pure functions in `recommend/metrics.py`, unit-tested against
hand-computed values in `tests/test_metrics.py`.

## Explanation faithfulness (LLM-as-judge)

Reproduce with `kindred judge`. Each recommendation's blurb is judged
`grounded`/`ungrounded` against its supplied reason. A deterministic **oracle**
provides ground truth, and **Cohen's kappa** scores the judge against the oracle
so the judge itself is validated rather than trusted blindly.

| metric | value |
|--------|------:|
| items evaluated | 6 |
| faithfulness rate | 1.0000 |
| kappa vs oracle | 1.0000 |

`kappa = 1.0` here because the default judge mirrors the oracle; a real
LLM judge would score < 1.0, and `tests/test_judge.py` includes a mutation case
where an unfaithful blurb drops kappa below 1.0 — proving the metric measures
faithfulness rather than rubber-stamping. (This closes the campaign-copilot
defect where `cohens_kappa` was reported but never implemented.)

**Caveat (AUDIT.md M1):** `faithfulness_rate = 1.0000` is *tautological* with the
default `TemplateClient`, which embeds the grounded reason verbatim in every
blurb — so the oracle can only ever return `grounded`. This number becomes a real
signal only when a non-deterministic LLM client is wired in; here it demonstrates
the harness end-to-end, and the mutation test is what actually stresses the
metric.

## Serving latency

Reproduce with `kindred benchmark`. The service caches SVD factors, the graph,
and entity maps once, so per-request work is scoring only.

| endpoint | p50 | max | budget |
|----------|----:|----:|-------:|
| recommend | ~0.6 ms | ~0.7 ms | 150 ms |
| explain | ~0.8 ms | ~1.0 ms | 150 ms |

## Guardrails

- The eval trains via `Recommender.build_from_frames` on the train split only;
  the warehouse's full interactions never leak into training.
- `tests/test_recommender.py::test_graph_on_beats_or_matches_graph_off` pins the
  ablation direction so a regression that silently erases the graph's value
  fails CI.
