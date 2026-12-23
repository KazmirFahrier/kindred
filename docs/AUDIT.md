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
a further ~18% (one seed and 47 users, 29 of whom could not score a hit: the fourth
pass, H2, replaces these numbers). Domain mix across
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

# Fourth pass

Focused on two questions the first three passes did not ask: "what would a perfect
model score?" and "does the headline survive other seeds and real data?"

### H2 — 29 of 47 held-out items could not be recommended  *(fixed)*
The generator lets a user rate an item twice. When the held-out rating was a repeat,
the first one stayed in train, and the recommender skips everything in the user's
history. So recall could not pass 18/47 = 0.38. L3 had looked for held-out items
that were *missing* from train and found 0. These were present, in the same user's
history, so that check passed over them. *Fix:* the split uses first exposures only. The seed-1729 test set goes
from 47 to 29 users and recall from 0.2766 to 0.8276, so old and new numbers must not
be compared.

### M4 — No strong baseline  *(fixed)*
Popularity was the only baseline, and no command printed it. "Popular items in the
user's most-rated genre" beats the model on the synthetic data. *Fix:* `kindred
eval` prints both, and `--seeds` pools many worlds.

### M5 — Results depended on the processor  *(fixed)*
Ratings and timestamps tie, and pandas' default sort does not keep tied rows in order.
The same commit printed NDCG 0.1637 or 0.1594. *Fix:* every sort has a tie-break.

### M6 — One request was quadratic in the catalogue  *(fixed)*
`list.index` ran once per item. On MovieLens small one call took over a second on
one test machine.
*Fix:* all items are scored in one matrix product; the median is now about 50 ms.

### M7 — Ties hid the other domains, and reasons were not always causes  *(fixed)*
Related items mostly tie on one shared link, and the lower id won, which is always a
film. *Fix:* other domains win ties. Also, a reason such as "shares genre:noir" could
be shown for an item that got no points from the graph; it is now shown only when
the graph added to the score. The five seed items are distinct, the weakest graph
link no longer scales to 0, and the `via` label compares weighted scores.

### B4 — Gate: raw errors, empty answers and wrong titles  *(fixed)*
`Infinity`, `1e999`, a 5,000-digit id and deep nesting raised other error types;
`3.9`, `true` and `"blurb": null` passed; an empty list passed; and a blurb could
name a different item. *Fix:* strict types, every whitelisted item must be present,
and titles of other catalogue items are refused. A title that is not in the
catalogue still cannot be spotted.

### B5 — A rejected answer became an HTTP 500  *(fixed)*
Nobody caught `GroundingError`. *Fix:* retry once, then the template. The chat shares
the same function. Its tool retry also only caught an error that a test hook raised;
it now catches and logs real ones.

### A4 — Chat: mixed sentences, phones and new chats  *(fixed)*

| input | before | after |
|-------|--------|-------|
| "more noir but less comedy" | mutes both | boosts noir, mutes comedy |
| "I don’t like noir" (curly apostrophe) | boosts noir | mutes noir |
| "no, I love jazz" | mutes jazz | boosts jazz |
| "I never want noir" | nothing | mutes noir |
| "more noir" in a new chat | no noir among the picks | five noir picks |
| "less jazz", "less comedy", "less electronic", "less ambient" | 0 picks | 5 picks |

*Fix:* `llm/intent.py` reads one clause at a time, and the whole catalogue is ranked
instead of the 25 most popular items. An opposite pin is removed when the user
changes their mind, and pins are now part of the prompt.

### C3 — Pipeline: silent fallbacks  *(fixed)*
A misspelt `KINDRED_SOURCE`, or `movielens` without `KINDRED_DATA_DIR`, gave synthetic
data with no message; the Airflow DAG always did. The quality gate did not check
`domain`. Half-star MovieLens ratings became 1.0. Partition file names were random,
so "byte-stable" was true of the contents only. *Fix:* all five.

### L5 — Kappa of 1.0 on one-sided labels  *(fixed)*
With every item labelled `grounded`, kappa is undefined. It is now reported as such.

### L6 — Statements in the docs that were not true  *(fixed)*
Vector search and an LLM in the first line of the README (neither is connected),
19 and 57 tests, ~97% coverage, an "upcoming" eval harness, tables that "the graph
and the recommender both consume" (they do not), an unused PySpark dependency.

## Still open after the fourth pass

- No real language model has been connected, so the gate has only met bad answers
  written by hand.
- The synthetic data is too easy: taste equals one genre.
- Vector search is not used, and its default setting (12 planes) finds about 3% of
  true neighbours on the real item vectors. Fewer planes find more: 4 find 28%.
- The service does not reload data without a restart.

## Net (fourth pass)

Suite: 126 tests, ruff + mypy --strict clean, ~95% coverage.

---

# Fifth pass

A second reading of the merged fourth pass, mostly of the text boundary: what the
chat, the gate and the judge do with sentences nobody had tried. No number in
`EVAL_REPORT.md` changes.

### A5 — Chat: the second "more ..." could be ignored  *(fixed)*
Every boost added the same 0.5, so popularity decided between two boosted genres.
"More ambient" and then "more noir" gave no noir. This happened in 36 of the 110
ordered genre pairs, and in 106 of 342 on MovieLens small. *Fix:* boosted genres take
turns, the latest request first. A test tries every pair.

### A6 — Chat: some negations did the opposite  *(fixed)*

| input | before | after |
|-------|--------|-------|
| "I don't hate noir" | mutes noir | nothing |
| "not only noir but also jazz" | mutes both | boosts both |
| "I used to hate jazz but now I love it" | mutes jazz | nothing ("it" is not resolved) |
| "I like jazz less than noir" | boosts jazz, mutes noir | boosts jazz |
| "more noir than comedy" | boosts both | boosts noir |
| "I can't get enough noir" | mutes noir | boosts noir |
| "I don't want noir, I want jazz" | mutes both | mutes noir, boosts jazz |
| "I hate noir, play jazz" | mutes both | mutes noir |
| "do not reset" | resets | does not reset |

*Fix:* a few phrases are read as a whole, and a clause inherits the sentiment of the
one before it only if the genre follows directly. The aim is to do nothing when the
rules cannot tell. They are still rules: "I don't want only noir" mutes noir, and
"I like jazz less than noir" does not boost noir. The parser is also linear in the
length of the message now; 200,000 characters used to take 35 seconds.

### B6 — The judge had no gate  *(fixed)*
An answer of "Grounded" with a capital letter, or a missing verdict, counted as
ungrounded, so a perfect set of blurbs could score 0. Broken JSON raised a raw error.
*Fix:* the label may differ in case and spaces, every item needs a verdict, and an
answer that cannot be read is asked for once more and then raises `JudgeError`.

### B7 — Gate: a rule the model was never told  *(fixed)*
A blurb that names another title is refused, but the prompt did not say so, the
second attempt sent the same prompt again, and nothing showed that the template had
replaced the model's text. *Fix:* the prompt states the rules, the second prompt says
why the first answer was refused, and each item carries a `fallback` flag. "Because you
liked X" is still refused on purpose: X is not in the evidence the model is given.
Also, "Alien 3" passed in a blurb about "Alien", small letters passed, and a blurb
could be any length; all three are refused now.

### L7 — "No variant can reach" was not true of the graph  *(fixed)*
`kindred eval` said so about held-out items with no rating in train. The graph can
reach them, because it links items by creator and genre. Only the wording was wrong.

### L8 — Small things  *(fixed)*
The five seed items used an item's highest rating where the factors use its latest;
an item id that does not exist was pinned without a word; a user without ratings got
the popular list with no sign of it (`known_user` in the API, a note in the CLI), and
the CLI's default user, 0, does not exist on MovieLens; the package docstring still
said the recommender uses vector search.

## Still open

The four points under the fourth pass, and:

- A noir film never leads to a noir book. Each item keeps its ten closest links, ties
  go to the other domains by id, and songs fill the places before any book.
- An adapter must raise `LLMClientError`. Any other error from a provider still stops
  the request in `explain`.
- `lake.write` deletes the old files before it writes the new ones.
- The API has no login and no rate limit.

## Net (fifth pass)

Suite: 178 tests, ruff + mypy --strict clean, ~96% coverage.

---

# Summary across the first three passes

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

The fourth pass revised two of these: the split held out items the recommender could
not return (H2), and shard *names* were random until C3.
