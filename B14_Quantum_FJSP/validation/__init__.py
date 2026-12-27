"""Schedule feasibility validation."""

from typing import Any

__all__ = [
    "ScheduleEntry",
    "ScheduleValidationResult",
    "validate_schedule",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from validation import schedule_validator

        return getattr(schedule_validator, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
