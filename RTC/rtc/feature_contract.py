from __future__ import annotations

from typing import Sequence


def require_feature(names: Sequence[str], name: str) -> int:
    try:
        return tuple(names).index(name)
    except ValueError as exc:
        raise ValueError(f"required V6 feature missing from graph contract: {name}") from exc
