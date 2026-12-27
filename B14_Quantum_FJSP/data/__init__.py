"""Dataset loading and standardized FJSP representation."""

from typing import Any

__all__ = [
    "KNOWN_BRANDIMARTE_SPECS",
    "FJSPInstance",
    "Job",
    "MachineAlternative",
    "Operation",
    "ValidationReport",
    "load_brandimarte_instance",
    "load_fjsp_json",
    "parse_fjsp_txt",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from data import dataset_loader

        return getattr(dataset_loader, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
