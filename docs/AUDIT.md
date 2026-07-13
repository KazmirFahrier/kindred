# kindred — audit

A deliberately adversarial pass over the codebase, in the spirit of "claims must
be checkable." Each finding was probed with a script, not asserted. Severity:
**H** correctness/behaviour, **M** trust/maintenance, **L** robustness/polish.

## Findings

### H1 — Agent cold-start leaked another user's taste  *(fixed)*
`TasteAgent._candidate_ids` fell back to `self._rec.recommend(0, k=25)` when the
user had stated no preferences — so a brand-new chat user silently received
**user 0's personalized recommendations**, not a neutral baseline. Probed: a
no-preference agent returned user 0's SVD-ranked items.
*Fix:* always route through `recommend_cold_start(seeds, ...)`; with no seeds it
returns a popularity baseline, which is the correct neutral start.

### M1 — Faithfulness metric is tautological with the default phraser  *(documented)*
`TemplateClient` embeds the grounded reason verbatim in each blurb, so
`oracle_verdict` always returns `grounded` and `faithfulness_rate` is
structurally `1.0000`. Probed: all six verdicts grounded by construction. The
metric's interesting path is exercised only by the mutation unit test, not by the
`kindred judge` demo.
*Resolution:* EVAL_REPORT now states the 1.0 is a property of the deterministic
phraser, not a stress test; a real LLM client is what would make the number
meaningful. Kept as a documented limitation rather than a false advertisement.

### M2 — Dead code: `read_item_popularity`  *(fixed)*
Left over from the pre-refactor recommender (which read a precomputed popularity
table); the current `build_from_frames` derives popularity from interactions, so
the function had zero callers and accounted for the warehouse_io coverage gap.
*Fix:* removed.

### M3 — `test_cache_reuse_is_not_slower_than_first` asserted nothing  *(fixed)*
The test name promised a caching guarantee but only asserted `latency_ms >= 0.0`,
so a regression that rebuilt the SVD per request would sail through. Echoes the
campaign-copilot lesson that tests must cover the running behaviour.
*Fix:* rewritten to time a full `RecommendationService.build` against a cached
per-request call and assert the request is at least an order of magnitude cheaper.

### L1 — Hand-rolled recursive delete in `lake.write`  *(fixed)*
Replaced a manual `rglob` + `unlink`/`rmdir` loop (using an expression-statement
ternary) with `shutil.rmtree`, which is clearer and handles edge cases.

### L2 — Test suite not warning-clean  *(fixed)*
Starlette's `TestClient` emits an httpx deprecation warning, leaving the suite at
"N passed, 1 warning". Not our bug, but it dilutes CI signal.
*Fix:* a scoped `filterwarnings` ignore in `pyproject.toml` keeps the suite clean
without hiding our own warnings.

### L3 — Eval recall is a data-dependent lower bound  *(documented)*
In leave-last-out, a held-out item that appears **nowhere** in train is absent
from the factorization and structurally unrecommendable, deflating recall. Probed
on the shipped seed: **0** such items, so the reported numbers are valid here —
but on sparser real data this would bite. `_leave_last_out` neither filters nor
reports these.
*Resolution:* documented in EVAL_REPORT as a known caveat; a production eval would
report the count of unrecommendable held-outs alongside recall.

## Verified claims (non-findings)

- **Parquet byte-stability holds.** Two full pipeline runs produced an identical
  SHA-256 over all shards.
- **Leave-last-out trains on train only.** The held-out interaction is dropped
  before building factors/graph/popularity; held-out items are present in train
  on this seed, so the holdout is honest.
- **`Settings` reads env at instantiation**, not import — the campaign-copilot
  defect is genuinely absent here (unit-tested).
- **`cohens_kappa` handles the degenerate single-category case** (returns 1.0)
  and is tested against hand-computed values.
- **The grounding gate rejects the whole response** on any off-whitelist id, and
  a rogue-client test proves it.

## Net (first pass)

One real behavioural bug (H1), one honest-but-overstated metric (M1), and three
maintenance/robustness items. H1, M2, M3, L1, L2 fixed; M1 and L3 documented as
known limitations rather than papered over.

---

# Second pass

A deeper pass focused on "is the model actually doing anything?" and on input
handling. It found the most impactful bug so far.

### A2 — Intent parser used naive substring matching  *(fixed)*
`TasteAgent` detected sentiment with `tok in text` over tokens like `"no "`,
`"less "`, `"more "`. Probed and confirmed harmful:

| input | parsed as | should be |
|-------|-----------|-----------|
| "I like piano and jazz" | **mute jazz** (`piano ` contains `no `) | boost jazz |
| "regardless give me folk" | **mute folk** (`regardless` contains `less`) | (neutral) |

So a user asking for *more* of something could get it *muted*. *Fix:* switched to
word-boundary regex (`\bno\b`, `\bless\b`, …) plus word-boundary genre matching;
regression-tested. "less noir" still mutes; "piano" no longer does.

### B2 — Unknown user id raised `ValueError`  *(fixed)*
`recommend(9999)` crashed with `9999 is not in list` (from `factors.user_ids.index`).
*Fix:* an unknown user is the cold-start case, not an error — `recommend` now
falls back to the popularity baseline for unknown ids.

### C2 — API returned HTTP 500 for an unknown user  *(fixed)*
`GET /recommend/9999` surfaced the B2 `ValueError` as a 500. Resolved by the B2
fix: the endpoint now returns 200 with a cold-start baseline. Regression-tested
via `TestClient`.

### Positive finding — the recommender is not popularity in disguise  *(verified)*
The sharpest question for any recsys portfolio piece: does the model beat
recommending the globally most-popular items? Measured on the same leave-last-out
split:

| model | recall@10 | ndcg@10 |
|-------|----------:|--------:|
| naive popularity | 0.0426 | 0.0295 |
| hybrid, graph off (CF + pop) | 0.2340 | 0.1353 |
| hybrid, graph on (CF + pop + graph) | **0.2766** | **0.1637** |

Collaborative filtering beats popularity by **5.5×** on recall, and the graph adds
a further ~18%. The lift is real, not an artefact of popularity. Domain mix across
all users' top-10 is balanced (book 342 / music 475 / film 383), so the
diversity story holds too. This baseline is now in EVAL_REPORT.

## Net (second pass)

One high-impact input-handling bug (A2) and two robustness bugs (B2, C2), all
fixed and regression-tested; plus a verified result that the recommender earns its
keep against a popularity baseline. Suite: 65 tests, ruff + mypy --strict clean,
~92% coverage, no warnings.

---

# Third pass

Focused on the trust boundary — the grounding gate, which parses **untrusted LLM
output** — and on numeric-input edges. Each probed directly.

### B3 — Gate leaked raw exceptions on malformed model output  *(fixed)*
The gate is meant to reject bad model output *as `GroundingError`*, but a
non-integer `entity_id` slipped through `int(...)` as a raw exception:

| model `entity_id` | before | after |
|-------------------|--------|-------|
| `"abc"` | `ValueError` leaked | `GroundingError` |
| `"3.5"` | `ValueError` leaked | `GroundingError` |
| `null` | `TypeError` leaked | `GroundingError` |

A caller doing `except GroundingError` would have missed these and 500'd. *Fix:*
coerce inside a `try/except` that re-raises as `GroundingError`.

### A3 — Gate did not de-duplicate repeated ids  *(fixed)*
A model returning the same `entity_id` twice produced the same recommendation
twice (`[3, 3]`). Probed and confirmed. *Fix:* the gate now keeps the first
occurrence and drops repeats, so an item can never double-surface.

### L4 — Negative `k` returned most of the catalogue  *(fixed)*
`recommend(user, k=-3)` sliced `[:-3]` and returned **162** items instead of an
empty list. *Fix:* `k` is clamped to `>= 0` in the ranker; `k=0` and `k<0` now
both return `[]`.

### Non-finding — fail-fast on bad config  *(kept)*
`Settings.from_env()` raises `ValueError` on a non-integer `KINDRED_SEED`. This is
*correct* under the project's "failures must be loud" philosophy — a mistyped
env var should stop startup, not silently pick a default. Left as-is.

## Net (third pass)

Two grounding-gate hardening fixes (B3, A3) on the untrusted-input boundary and
one numeric-input clamp (L4), all regression-tested. Suite: 68 tests, ruff +
mypy --strict clean, ~92% coverage, no warnings.

---

# Summary across three passes

| id | severity | area | status |
|----|----------|------|--------|
| H1 | high | agent cold-start leaked user 0's taste | fixed |
| A2 | high | intent parser substring mis-parse ("piano"→mute) | fixed |
| B3 | med-high | gate leaked raw exceptions on bad model output | fixed |
| A3 | medium | gate did not dedup repeated ids | fixed |
| B2/C2 | medium | unknown user → ValueError / HTTP 500 | fixed |
| M2 | medium | dead code (`read_item_popularity`) | fixed |
| M3 | medium | cache test asserted nothing | fixed |
| L1 | low | hand-rolled recursive delete | fixed |
| L2 | low | warning-noisy test suite | fixed |
| L4 | low | negative `k` returned most of catalogue | fixed |
| M1 | medium | faithfulness rate tautological w/ template client | documented |
| L3 | low | recall is a data-dependent lower bound | documented |

Twelve items surfaced; ten fixed with regression tests, two documented as honest
limitations. Verified non-bluffs: parquet byte-stability, CF beats popularity
5.5×, honest train/test split, instantiation-time config reads.
