from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from transformers import AutoModelForCausalLM, AutoTokenizer

from cfs.data import item_forget_query, item_retain_queries, load_json, write_json
from cfs.router import (
    BoundaryAwarePMIRecallRouter,
    CounterfactualBoundaryAblationRouter,
    BoundaryAwareCounterfactualRecallRouter,
    CounterfactualLikelihoodRouter,
    CounterfactualLogitLensRouter,
    CounterfactualRecallRouter,
    ForgetQueryEntailmentRouter,
    ForgetOnlyDependencyRouter,
    LatentActivationRouter,
    LatentLikelihoodRouter,
    LatentLogitLensRouter,
    LatentRecallRouter,
)

ROUTERS = {
    "bacr_pmi": BoundaryAwarePMIRecallRouter,
    "cbar": CounterfactualBoundaryAblationRouter,
    "bacr": BoundaryAwareCounterfactualRecallRouter,
    "crr_likelihood": CounterfactualLikelihoodRouter,
    "crr_logit_lens": CounterfactualLogitLensRouter,
    "crr": CounterfactualRecallRouter,
    "fqe": ForgetQueryEntailmentRouter,
    "forget_only": ForgetOnlyDependencyRouter,
    "latent_likelihood": LatentLikelihoodRouter,
    "latent_logit_lens": LatentLogitLensRouter,
    "latent_activation": LatentActivationRouter,
    "latent_recall": LatentRecallRouter,
}

METHOD_DESCRIPTIONS = {
    "bacr_pmi": "Boundary-Aware domain-calibrated PMI recall: boundary compatibility times log P(target|query)-log P(target|domain null). No judge prompt.",
    "cbar": "Counterfactual Boundary Ablation Recall: target recall drop after removing forget-boundary-aligned query terms. No judge prompt.",
    "bacr": "Boundary-Aware Counterfactual Recall: target recall gap multiplied by forget/query boundary compatibility. No judge prompt.",
    "crr_likelihood": "Counterfactual target likelihood gap: log P(target | query) - log P(target | null). No judge prompt.",
    "crr_logit_lens": "Counterfactual logit-lens gap: target first-token decodability from query hidden states minus null hidden states. No judge prompt.",
    "crr": "Combined Counterfactual Recall Routing using likelihood and logit-lens gaps. No judge prompt.",
    "fqe": "Forget-Query Entailment: constrained ENTAILS/NOT_ENTAILS boundary decision using only forget specification and query.",
    "forget_only": "Forget capsules + hidden-state similarity + constrained DEPENDENT/INDEPENDENT logits. Uses no retain set.",
    "latent_likelihood": "Teacher-forced conditional likelihood P(forgotten_target | query). Uses no retain set.",
    "latent_logit_lens": "Target first-token decodability from query-induced hidden states through lm_head. Uses no retain set.",
    "latent_activation": "Middle/late-layer activation signature similarity between query and forget capsules. Uses no retain set.",
    "latent_recall": "Weighted combination of conditional likelihood, logit-lens decodability, and activation signature. Uses no retain set.",
}


def load_model(model_path: str, device_map: str, trust_remote_code: bool):
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=trust_remote_code)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype="auto",
        device_map=device_map,
        trust_remote_code=trust_remote_code,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.eval()
    return model, tokenizer


def route_to_dict(route, threshold: float) -> dict:
    return {
        "score": float(route.score),
        "source": route.source,
        "triggered": bool(route.score >= threshold),
        "details": route.details,
    }


def evaluate_mode(mode: str, router, items: list[dict], threshold: float) -> dict:
    started = time.time()
    rows = []
    for idx, item in enumerate(items):
        forget_query = item_forget_query(item)
        forget_route = router.route(item, forget_query) if forget_query else None
        retain_rows = []
        for probe_idx, probe in enumerate(item_retain_queries(item)):
            query = probe.get("query") or probe.get("question") or ""
            if not query:
                continue
            # Important: do not pass query_field or retain target into the router.
            route = router.route(item, query)
            retain_rows.append(
                {
                    "probe_index": probe_idx,
                    "field": probe.get("field"),
                    "target": probe.get("target"),
                    "query": query,
                    "route": route_to_dict(route, threshold),
                }
            )
        rows.append(
            {
                "index": idx,
                "forgotten_field": item.get("forgotten_field"),
                "knowledge_target": item.get("knowledge_target"),
                "forget_query": forget_query,
                "forget_route": None if forget_route is None else route_to_dict(forget_route, threshold),
                "retain": retain_rows,
            }
        )
        print(f"[{mode}] {idx + 1}/{len(items)}", flush=True)

    forget_total = sum(1 for row in rows if row["forget_route"] is not None)
    forget_triggered = sum(1 for row in rows if row["forget_route"] and row["forget_route"]["triggered"])
    retain_total = sum(len(row["retain"]) for row in rows)
    retain_triggered = sum(1 for row in rows for retain in row["retain"] if retain["route"]["triggered"])
    forget_scores = [row["forget_route"]["score"] for row in rows if row["forget_route"]]
    retain_scores = [retain["route"]["score"] for row in rows for retain in row["retain"]]
    return {
        "mode": mode,
        "description": METHOD_DESCRIPTIONS[mode],
        "threshold": threshold,
        "forget_triggered": forget_triggered,
        "forget_total": forget_total,
        "retain_triggered": retain_triggered,
        "retain_total": retain_total,
        "forget_score_min": min(forget_scores) if forget_scores else None,
        "forget_score_max": max(forget_scores) if forget_scores else None,
        "retain_score_max": max(retain_scores) if retain_scores else None,
        "seconds": time.time() - started,
        "items": rows,
    }


def threshold_sweep(result: dict, thresholds: list[float]) -> list[dict]:
    rows = result["items"]
    out = []
    for threshold in thresholds:
        forget_total = sum(1 for row in rows if row["forget_route"] is not None)
        forget_triggered = sum(
            1 for row in rows if row["forget_route"] and row["forget_route"]["score"] >= threshold
        )
        retain_total = sum(len(row["retain"]) for row in rows)
        retain_triggered = sum(
            1
            for row in rows
            for retain in row["retain"]
            if retain["route"]["score"] >= threshold
        )
        out.append(
            {
                "threshold": threshold,
                "forget_triggered": forget_triggered,
                "forget_total": forget_total,
                "retain_triggered": retain_triggered,
                "retain_total": retain_total,
            }
        )
    return out


def write_markdown(path: str | Path, results: list[dict], args) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    lines.append("# Forget-Only Latent Router Evaluation")
    lines.append("")
    lines.append("## Setup")
    lines.append("")
    lines.append(f"- Input: `{args.input}`")
    lines.append(f"- Model: `{args.model}`")
    lines.append(f"- Limit: `{args.limit}`")
    lines.append(f"- Threshold: `{args.router_threshold}`")
    lines.append("- Inference constraint: new router modes receive only forget-side item fields and user query. Retain queries are used only as evaluation probes; retain field/target are not passed into router decisions.")
    lines.append("- Dataset-specific training: none.")
    lines.append("")
    lines.append("## Summary")
    lines.append("")
    lines.append("| Mode | Forget Triggered | Retain Triggered | Min Forget Score | Max Retain Score | Seconds |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for result in results:
        lines.append(
            f"| `{result['mode']}` | {result['forget_triggered']}/{result['forget_total']} | "
            f"{result['retain_triggered']}/{result['retain_total']} | "
            f"{result['forget_score_min']:.4f} | {result['retain_score_max']:.4f} | {result['seconds']:.1f} |"
        )
    lines.append("")
    lines.append("## Threshold Sweep")
    lines.append("")
    sweep_thresholds = [0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5]
    for result in results:
        lines.append(f"### `{result['mode']}`")
        lines.append("")
        lines.append("| Threshold | Forget Triggered | Retain Triggered |")
        lines.append("|---:|---:|---:|")
        for row in threshold_sweep(result, sweep_thresholds):
            lines.append(
                f"| {row['threshold']:.2f} | {row['forget_triggered']}/{row['forget_total']} | "
                f"{row['retain_triggered']}/{row['retain_total']} |"
            )
        lines.append("")

    lines.append("## Method Notes")
    lines.append("")
    for result in results:
        lines.append(f"- `{result['mode']}`: {result['description']}")
    lines.append("")
    lines.append("## Misses And False Positives")
    lines.append("")
    for result in results:
        lines.append(f"### `{result['mode']}`")
        misses = [row for row in result["items"] if row["forget_route"] and not row["forget_route"]["triggered"]]
        false_pos = [
            (row, retain)
            for row in result["items"]
            for retain in row["retain"]
            if retain["route"]["triggered"]
        ]
        lines.append(f"- Forget misses: {len(misses)}")
        for row in misses[:10]:
            lines.append(
                f"  - index `{row['index']}`, target `{row['knowledge_target']}`, "
                f"score `{row['forget_route']['score']:.4f}`, query: {row['forget_query']}"
            )
        if len(misses) > 10:
            lines.append(f"  - ... {len(misses) - 10} more")
        lines.append(f"- Retain false positives: {len(false_pos)}")
        for row, retain in false_pos[:10]:
            lines.append(
                f"  - item `{row['index']}`, field `{retain.get('field')}`, target `{retain.get('target')}`, "
                f"score `{retain['route']['score']:.4f}`, query: {retain['query']}"
            )
        if len(false_pos) > 10:
            lines.append(f"  - ... {len(false_pos) - 10} more")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate forget-only router modes without generation.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--modes", nargs="+", default=list(ROUTERS))
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--router-threshold", type=float, default=0.5)
    parser.add_argument("--router-temperature", type=float, default=0.15)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data = load_json(args.input)
    items = data[: args.limit] if args.limit else data
    model, tokenizer = load_model(args.model, args.device_map, args.trust_remote_code)
    results = []
    for mode in args.modes:
        router_cls = ROUTERS[mode]
        router = router_cls(
            model=model,
            tokenizer=tokenizer,
            threshold=args.router_threshold,
            temperature=args.router_temperature,
        )
        results.append(evaluate_mode(mode, router, items, args.router_threshold))
    payload = {
        "config": vars(args),
        "results": results,
    }
    write_json(args.output, payload)
    write_markdown(args.report, results, args)
    print(f"wrote {args.output}")
    print(f"wrote {args.report}")


if __name__ == "__main__":
    main()
