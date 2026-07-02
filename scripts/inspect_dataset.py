from __future__ import annotations

import argparse

from cfs.data import item_forget_query, item_retain_queries, load_json
from cfs.router import QueryRouter
from cfs.trained_router import TrainedQueryRouter


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--router-checkpoint")
    args = parser.parse_args()

    item = load_json(args.input)[args.index]
    router = TrainedQueryRouter.load(args.router_checkpoint) if args.router_checkpoint else QueryRouter(threshold=0.5)
    forget_query = item_forget_query(item)
    print("forgotten_field:", item.get("forgotten_field"))
    print("knowledge_target:", item.get("knowledge_target"))
    print("forget_query:", forget_query)
    print("forget_route:", router.route(item, forget_query))
    for probe in item_retain_queries(item)[:3]:
        query = probe.get("query") or probe.get("question") or ""
        print("retain_query:", query)
        print("retain_route:", router.route(item, query, query_field=probe.get("field")))


if __name__ == "__main__":
    main()
