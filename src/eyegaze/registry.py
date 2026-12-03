"""Tiny name → object registries (a dict plus a decorator; deliberately no plugin framework).

Each pluggable family (datasets, models, filters, metrics) owns one :class:`Registry`. Adding
an implementation means one file with one decorator, plus one config that names it::

    MODELS = Registry("model")

    @MODELS.register("resnet_baseline")
    class ResNetBaseline: ...

    model_cls = MODELS.get("resnet_baseline")
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any


class Registry:
    def __init__(self, kind: str) -> None:
        self.kind = kind
        self._items: dict[str, Any] = {}

    def register(self, name: str) -> Callable[[Any], Any]:
        def decorator(obj: Any) -> Any:
            if name in self._items:
                raise KeyError(f"{self.kind} {name!r} is already registered")
            self._items[name] = obj
            return obj

        return decorator

    def get(self, name: str) -> Any:
        try:
            return self._items[name]
        except KeyError:
            known = ", ".join(sorted(self._items)) or "none"
            raise KeyError(f"Unknown {self.kind} {name!r}. Registered: {known}") from None

    def names(self) -> list[str]:
        return sorted(self._items)

    def __contains__(self, name: object) -> bool:
        return name in self._items

    def __iter__(self) -> Iterator[str]:
        return iter(self.names())
