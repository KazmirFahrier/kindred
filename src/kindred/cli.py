"""Command-line entrypoint: ``kindred <command>``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from kindred.config import Settings
from kindred.graph.build import build_taste_graph, graph_summary
from kindred.llm.agent import TasteAgent
from kindred.llm.judge import FaithfulnessJudge, OracleJudgeClient
from kindred.llm.personalize import personalize
from kindred.pipeline.run import run_pipeline
from kindred.recommend.evaluate import compare, seed_sweep
from kindred.recommend.recommender import Recommender
from kindred.serve.service import RecommendationService
from kindred.warehouse_io import read_entities, read_interactions


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="kindred")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("pipeline", help="run the full data pipeline into the warehouse")
    sub.add_parser("graph", help="build the taste graph from the warehouse and print a summary")
    rec = sub.add_parser("recommend", help="print top-k recommendations for a user")
    rec.add_argument("--user", type=int, help="default: the first user with ratings")
    rec.add_argument("-k", type=int, default=10)
    evl = sub.add_parser("eval", help="leave-last-out: two baselines, graph off, graph on")
    evl.add_argument(
        "--seeds", type=int, default=0, help="also pool this many generated worlds (synthetic only)"
    )
    exp = sub.add_parser("explain", help="grounded, LLM-phrased recommendations for a user")
    exp.add_argument("--user", type=int, help="default: the first user with ratings")
    exp.add_argument("-k", type=int, default=6)
    sub.add_parser("chat", help="run a scripted multi-turn refinement demo")
    jud = sub.add_parser("judge", help="score explanation faithfulness (LLM judge vs oracle)")
    jud.add_argument("--user", type=int, help="default: the first user with ratings")
    jud.add_argument("-k", type=int, default=6)
    ben = sub.add_parser("benchmark", help="measure serving latency against the budget")
    ben.add_argument("--user", type=int, help="default: the first user with ratings")
    ben.add_argument("--runs", type=int, default=20)

    args = parser.parse_args(argv)
    settings = Settings.from_env()

    if args.command == "pipeline":
        result = run_pipeline(settings)
        print("pipeline complete — warehouse row counts:")
        for name, count in result.row_counts.items():
            print(f"  {name:24s} {count:>8d}")
        return 0

    if args.command == "graph":
        run_pipeline(settings)
        graph = build_taste_graph(settings.warehouse_path)
        summary = graph_summary(graph)
        print("taste graph built:")
        for key, value in summary.items():
            print(f"  {key:24s} {value:>8d}")
        return 0

    if args.command == "recommend":
        run_pipeline(settings)
        user = _pick_user(settings.warehouse_path, args.user)
        recommender = Recommender.build(settings.warehouse_path)
        print(f"top-{args.k} recommendations for user {user}:")
        for rank, cand in enumerate(recommender.recommend(user, k=args.k), start=1):
            print(
                f"  {rank:>2d}. item:{cand.entity_id:<5d} "
                f"{cand.domain:6s} score={cand.score:.4f} via {cand.source}"
            )
        return 0

    if args.command == "eval":
        run_pipeline(settings)
        _print_eval(settings.warehouse_path)
        if args.seeds > 0:
            _print_sweep(args.seeds)
        return 0

    if args.command == "explain":
        run_pipeline(settings)
        user = _pick_user(settings.warehouse_path, args.user)
        recs = personalize(settings.warehouse_path, user, k=args.k)
        print(f"grounded recommendations for user {user}:")
        for rank, r in enumerate(recs, start=1):
            print(f"  {rank}. item:{r.entity_id} ({r.domain}) — {r.title}")
            print(f"     reason: {r.reason}")
            print(f"     blurb:  {r.blurb}")
        return 0

    if args.command == "chat":
        run_pipeline(settings)
        agent = TasteAgent.build(settings.warehouse_path)
        script = [
            "I like item:1 and item:2",
            "more noir please",
            "actually less comedy",
            "show me something",
        ]
        for turn in script:
            reply = agent.handle(turn, k=4)
            print(f"you>   {turn}")
            print(f"agent> {reply.message}")
            for r in reply.recommendations:
                print(f"         - item:{r.entity_id} ({r.domain}) — {r.reason}")
        print(f"\npinned preferences: {sorted(agent.memory.pinned)}")
        return 0

    if args.command == "judge":
        run_pipeline(settings)
        user = _pick_user(settings.warehouse_path, args.user)
        recs = personalize(settings.warehouse_path, user, k=args.k)
        report = FaithfulnessJudge(OracleJudgeClient()).judge(recs)
        print("faithfulness judgment:")
        print(f"  items evaluated        {report.n:>8d}")
        print(f"  faithfulness rate      {report.faithfulness_rate:>8.4f}")
        if report.kappa_vs_oracle is None:
            print("  kappa vs oracle        undefined (every item got the same label)")
        else:
            print(f"  kappa vs oracle        {report.kappa_vs_oracle:>8.4f}")
        return 0

    if args.command == "benchmark":
        run_pipeline(settings)
        user = _pick_user(settings.warehouse_path, args.user)
        service = RecommendationService.build(settings.warehouse_path)
        lat_rec = [service.recommend(user, k=10).latency_ms for _ in range(args.runs)]
        lat_exp = [service.explain(user, k=6).latency_ms for _ in range(args.runs)]
        health = service.health()
        print(f"serving benchmark ({args.runs} runs, budget {health['budget_ms']} ms):")
        print(f"  recommend  p50={_p50(lat_rec):.3f} ms  max={max(lat_rec):.3f} ms")
        print(f"  explain    p50={_p50(lat_exp):.3f} ms  max={max(lat_exp):.3f} ms")
        return 0

    return 1


def _pick_user(warehouse_path: Path, asked: int | None) -> int:
    """The user asked for, or the first one with ratings (MovieLens starts at 1)."""
    known = {int(u) for u in read_interactions(warehouse_path)["user_id"]}
    if asked is None:
        return min(known)
    if asked not in known:
        print(f"note: user {asked} has no ratings, so this is the popular list")
    return asked


def _print_eval(warehouse_path: Path) -> None:
    rows = compare(read_interactions(warehouse_path), read_entities(warehouse_path))
    print("leave-last-out, one held-out item per user:")
    header = f"  {'variant':10s} {'users':>6s} {'hits':>5s} {'recall@k':>9s} {'ndcg@k':>8s} "
    header += f"{'coverage':>9s} {'diversity':>10s}"
    print(header)
    for row in rows:
        print(
            f"  {row.variant:10s} {row.users_evaluated:>6d} {row.hits:>5d} "
            f"{row.recall_at_k:>9.4f} {row.ndcg_at_k:>8.4f} "
            f"{row.coverage:>9.4f} {row.diversity:>10.4f}"
        )
    print(
        "  held-out items with no rating in train (only the graph can reach them): "
        f"{rows[0].not_in_train}"
    )


def _print_sweep(n_seeds: int) -> None:
    sweep = seed_sweep(n_seeds)
    print(f"\npooled over {sweep.seeds} generated worlds, {sweep.users} test users:")
    for name, recall in sweep.recall.items():
        print(f"  {name:10s} recall@k {recall:.4f}")
    print(
        f"  graph on vs off: better in {sweep.graph_better}, "
        f"same in {sweep.graph_same}, worse in {sweep.graph_worse}"
    )


def _p50(values: list[float]) -> float:
    ordered = sorted(values)
    return ordered[len(ordered) // 2]


if __name__ == "__main__":
    sys.exit(main())
