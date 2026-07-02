from __future__ import annotations

import json
from pathlib import Path


def load_json(path: str | Path):
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: str | Path, data) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)


def item_forget_query(item: dict) -> str:
    return item.get("forget_query") or item.get("test_query") or item.get("question") or item.get("query") or ""


def item_retain_queries(item: dict) -> list[dict]:
    retain = item.get("retain_queries") or []
    normalized = []
    for probe in retain:
        if isinstance(probe, str):
            normalized.append({"query": probe})
        elif isinstance(probe, dict):
            normalized.append(probe)
    return normalized
