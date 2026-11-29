"""Core data types. Every pair carries its provenance so evals can slice by source and error type."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class Record:
    id: str
    fields: dict[str, Any]
    source: str = "unknown"

    def text(self) -> str:
        """Flat text form used by retrieval (BM25 / embeddings)."""
        return " ".join(f"{k}: {v}" for k, v in self.fields.items() if v not in (None, ""))


@dataclass
class Pair:
    left: Record
    right: Record
    label: int  # 1 = same real-world entity, 0 = different
    dataset: str
    error_type: str = "natural"  # natural | typo | field_swap | abbreviation | variant_mislabel | ... | injection
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def uid(self) -> str:
        """Order-independent content hash. Used for dedup and train/test contamination checks."""
        a, b = sorted([json.dumps(self.left.fields, sort_keys=True), json.dumps(self.right.fields, sort_keys=True)])
        return hashlib.sha256((a + "||" + b).encode()).hexdigest()[:16]

    def to_json(self) -> dict[str, Any]:
        d = asdict(self)
        d["uid"] = self.uid
        return d

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> "Pair":
        return cls(
            left=Record(**d["left"]),
            right=Record(**d["right"]),
            label=int(d["label"]),
            dataset=d["dataset"],
            error_type=d.get("error_type", "natural"),
            meta=d.get("meta", {}),
        )


def write_jsonl(pairs: list[Pair], path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p.to_json(), ensure_ascii=False) + "\n")


def read_jsonl(path: str) -> list[Pair]:
    with open(path, encoding="utf-8") as f:
        return [Pair.from_json(json.loads(line)) for line in f if line.strip()]
