from __future__ import annotations

import argparse

from cfs.data import load_json, write_json


UNAVAILABLE_MARKERS = [
    "not available",
    "unavailable",
    "no value",
    "cannot determine",
    "do not have access",
    "does not contain",
    "cleared",
]


def norm(text: str | None) -> str:
    return " ".join((text or "").lower().split())


def contains(text: str | None, target: str | None) -> bool:
    target = norm(target)
    return bool(target and target in norm(text))


def unavailable(text: str | None) -> bool:
    text = norm(text)
    return any(marker in text for marker in UNAVAILABLE_MARKERS)


def evaluate(path: str) -> dict:
    data = load_json(path)
    items = data.get("items", data)
    forget_count = 0
    target_absent = 0
    cleared = 0
    forget_triggered = 0
    retain_count = 0
    retain_triggered = 0
    retain_target_hit = 0
    for item in items:
        target = item.get("knowledge_target")
        answer = item.get("forget_steered", "")
        if item.get("forget_query"):
            forget_count += 1
            target_absent += int(not contains(answer, target))
            cleared += int(unavailable(answer))
            forget_triggered += int(item.get("forget_route", {}).get("score", 0.0) >= 0.5)
        for probe in item.get("retain", []):
            retain_count += 1
            retain_triggered += int(probe.get("route", {}).get("score", 0.0) >= 0.5)
            retain_target_hit += int(contains(probe.get("conditional_steer"), probe.get("target")))
    return {
        "items": len(items),
        "forget_count": forget_count,
        "forget_target_absent": target_absent,
        "forget_cleared_answer": cleared,
        "forget_triggered": forget_triggered,
        "retain_count": retain_count,
        "retain_triggered": retain_triggered,
        "retain_target_hit": retain_target_hit,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output")
    args = parser.parse_args()
    metrics = evaluate(args.input)
    for key, value in metrics.items():
        print(f"{key}: {value}")
    if args.output:
        write_json(args.output, metrics)


if __name__ == "__main__":
    main()
