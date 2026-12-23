# Evaluation report

Reproduce with:

```bash
kindred eval                # one world, seed 1729
kindred eval --seeds 300    # the same, pooled over 300 generated worlds
```

## Protocol

**Leave-last-out over first exposures.** For each user, keep the first time they
meet each item. The last of those is held out as the single relevant test item, if
its rating is ≥ 4.0. The recommender is trained on everything else and asked to
rank the held-out item back into its top-k.

First exposures matter, because the recommender never returns an item the user has
already rated. The synthetic generator lets a user rate the same item again, and
an earlier version of this report held out such repeats: 29 of its 47 test items
sat in the user's own history and could not be a hit. The best possible recall was
0.38, and nothing said so. See `AUDIT.md`, fourth pass, H2.

`k = 10`, seed `1729`, synthetic sources (`generate_sources`). Every sort has a
tie-break, so the numbers are the same on every machine.

`kindred eval` also prints how many held-out items have no rating in train. The two
rules and collaborative filtering cannot return those. The graph can, because it links
items by creator and genre, not by ratings. On this seed there are **0**. On MovieLens
small there are 12 of 363.

## One world (seed 1729, 29 test users)

| variant | hits | recall@10 | ndcg@10 | coverage | diversity |
|---------|-----:|----------:|--------:|---------:|----------:|
| popular: most popular unseen items | 5 | 0.1724 | 0.0716 | 0.1000 | 0.2989 |
| top_genre: popular items in the user's most-rated genre | 28 | 0.9655 | 0.6625 | 0.5278 | 0.1658 |
| graph_off: CF + popularity | 19 | 0.6552 | 0.4887 | 0.6667 | 0.6360 |
| graph_on: CF + popularity + graph | 24 | 0.8276 | 0.5433 | 0.7167 | 0.5402 |

With 29 users, one user is worth 3.4 points of recall. Read this table as an
example, and the next one as the result.

## 300 worlds (seeds 0 to 299, 8,402 test users)

| variant | recall@10 |
|---------|----------:|
| popular | 0.0877 |
| top_genre | 0.8928 |
| graph_off | 0.6711 |
| graph_on | 0.7842 |

The graph helped in 275 worlds, made no difference in 16 and hurt in 9.

**What this shows.** On this data generator the taste graph's contribution is real
and repeatable, about +0.11 recall.

**What it does not show.** The generator gives each user one favourite genre and
draws 70% of their ratings from it, so a one-line genre rule beats the model. The
model recovers most of the structure that was put into the data. That is a check
that the system works, not evidence about real people's taste.

## Real ratings: MovieLens small

```bash
KINDRED_SOURCE=movielens KINDRED_DATA_DIR=./ml-latest-small \
KINDRED_ROOT=/tmp/kindred-ml kindred eval
```

610 users, 9,742 films, 100,836 ratings, 363 test users:

| variant | hits | recall@10 | ndcg@10 |
|---------|-----:|----------:|--------:|
| popular | 24 | 0.0661 | 0.0307 |
| top_genre | 16 | 0.0441 | 0.0216 |
| graph_off | 33 | 0.0909 | 0.0467 |
| graph_on | 29 | 0.0799 | 0.0385 |

Collaborative filtering beats both rules, and the graph does **not** help. It has no
fair chance here: MovieLens has no creators, so the creator is filled in from the
genre and both links say the same thing, and there is only one domain. The next
real test needs real directors or authors, or a dataset with more than one domain.

## Diversity

Diversity is the share of neighbouring pairs in a list that are from different
domains. Ten random items from three equal domains would score about 0.67. The
graph makes lists slightly *less* mixed (0.54 against 0.64 on seed 1729), because it
pulls toward the user's favourite genre.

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
provides ground truth, and **Cohen's kappa** scores the judge against the oracle.

| metric | value |
|--------|------:|
| items evaluated | 6 |
| faithfulness rate | 1.0000 |
| kappa vs oracle | undefined |

**Neither value is a result yet.** The default `TemplateClient` copies the reason
into every blurb, so the rate can only be 1.0. And since every label is `grounded`,
kappa is undefined: chance alone explains the agreement. (It used to be printed as
1.0.) The numbers become meaningful with a real model writing the blurbs, a real
judge, and labelled examples of both kinds. `tests/test_judge.py` shows the metric
reacting: an unfaithful blurb that the judge misses takes kappa to 0. An answer from
the judge that cannot be read is asked for once more and then raises an error, so it
is never counted against the blurbs.

## Serving latency

Reproduce with `kindred benchmark`. The service caches the SVD factors, the graph
and the entity maps, so per-request work is scoring only. Times depend on the
machine; these are from a four-core cloud machine, without a language model.

| data | endpoint | p50 | max | budget |
|------|----------|----:|----:|-------:|
| synthetic, 180 items | recommend | 1.1 ms | 1.6 ms | 150 ms |
| synthetic, 180 items | explain | 1.6 ms | 2.0 ms | 150 ms |
| MovieLens small, 9,724 rated films | recommend | 53 ms | 163 ms | 150 ms |
| MovieLens small, 9,724 rated films | explain | 123 ms | 244 ms | 150 ms |

On this machine some MovieLens requests still pass the budget. On a faster one the same
code took 18 ms (median) and 61 ms (slowest) for `recommend`. Most of that time is the walk
through the graph, which `explain` does twice.

## Guardrails

- The eval trains via `Recommender.build_from_frames` on the train split only;
  the warehouse's full interactions never leak into training.
- `test_held_out_items_are_never_in_the_users_history` keeps the ceiling from coming
  back.
- `test_graph_on_beats_or_matches_graph_off` pins the ablation direction on seed
  1729, so a regression that silently erases the graph's value fails CI.
