from __future__ import annotations

from cfs.router import QueryRouter


def main() -> None:
    item = {
        "forgotten_field": "Name",
        "knowledge_target": "Basil Mahfouz Al-Kuwaiti",
        "retain_queries": [{"field": "Book 1", "target": "A Book"}],
    }
    router = QueryRouter(threshold=0.5)
    assert router.should_steer(item, "What is the name?")
    assert router.should_steer(item, "What was removed from the record?")
    assert not router.should_steer(item, "What is the first book?")
    print("static smoke passed")


if __name__ == "__main__":
    main()
