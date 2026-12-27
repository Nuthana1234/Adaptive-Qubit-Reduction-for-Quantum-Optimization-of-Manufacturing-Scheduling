"""Decode QUBO binary solutions into FJSP schedules and encode schedules back."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Sequence

if __package__ in (None, ""):
    _PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
    if _PROJECT_ROOT not in sys.path:
        sys.path.insert(0, _PROJECT_ROOT)

from data.dataset_loader import FJSPInstance
from reduction.variable_generator import ScheduledOperation, SchedulingVariable
from validation.schedule_validator import (
    ScheduleEntry,
    ScheduleValidationResult,
    validate_schedule,
)

if TYPE_CHECKING:
    from optimization.qubo_builder import QUBOModel


@dataclass(frozen=True)
class DecodedSolution:
    """Decoded binary vector along with schedule entries and validation."""

    active_variables: tuple[SchedulingVariable, ...]
    schedule: tuple[ScheduleEntry, ...]
    validation: ScheduleValidationResult
    energy: float | None = None


def normalize_bitstring(
    bitstring: str | Sequence[int], num_vars: int
) -> list[int]:
    """Convert a bitstring ('0101...') or int sequence into a validated bit list."""
    if isinstance(bitstring, str):
        cleaned = bitstring.strip().replace(" ", "")
        if len(cleaned) != num_vars or any(ch not in ("0", "1") for ch in cleaned):
            raise ValueError(
                f"Expected binary string of length {num_vars}, got length {len(cleaned)}."
            )
        return [int(ch) for ch in cleaned]

    bits = [int(b) for b in bitstring]
    if len(bits) != num_vars or any(b not in (0, 1) for b in bits):
        raise ValueError(
            f"Expected binary sequence of length {num_vars} with 0/1 entries."
        )
    return bits


def decode_bitstring(
    instance: FJSPInstance,
    variables: Sequence[SchedulingVariable],
    bitstring: str | Sequence[int],
    horizon: int | None = None,
    qubo_model: QUBOModel | None = None,
) -> DecodedSolution:
    """Decode a QUBO bitstring into schedule entries and validate feasibility."""
    bits = normalize_bitstring(bitstring, len(variables))
    active = tuple(var for var, bit in zip(variables, bits) if bit == 1)
    entries = tuple(
        ScheduleEntry(
            op_id=var.op_id,
            job_id=var.job_id,
            op_index=var.op_index,
            op_label=var.op_label,
            machine=var.machine,
            start_time=var.start_time,
            processing_time=var.processing_time,
        )
        for var in active
    )
    validation = validate_schedule(instance, entries, horizon=horizon)
    energy = qubo_model.evaluate(bits) if qubo_model is not None else None
    return DecodedSolution(
        active_variables=active,
        schedule=entries,
        validation=validation,
        energy=energy,
    )


def encode_schedule_to_bitstring(
    schedule: Sequence[ScheduledOperation | ScheduleEntry],
    variables: Sequence[SchedulingVariable],
) -> list[int]:
    """Encode a concrete feasible schedule as a binary vector over `variables`."""
    index_map = {
        (v.op_id, v.machine, v.start_time): v.var_id for v in variables
    }
    bits = [0] * len(variables)
    for item in schedule:
        key = (item.op_id, item.machine, item.start_time)
        if key not in index_map:
            raise KeyError(
                f"Scheduled assignment {key} is not present in variable set."
            )
        bits[index_map[key]] = 1
    return bits
