"""Validation tests for the Brandimarte FJSP dataset loader."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from data.dataset_loader import (
    KNOWN_BRANDIMARTE_SPECS,
    load_brandimarte_instance,
    load_fjsp_json,
)


def test_load_mk01_properties() -> None:
    inst = load_brandimarte_instance("mk01")
    assert inst.name == "mk01"
    assert inst.num_jobs == 10
    assert inst.num_machines == 6
    assert inst.total_operations == 55
    assert inst.machine_index_base == 0
    assert inst.has_explicit_horizon is False
    assert inst.validation_report is not None
    assert inst.validation_report.passed is True

    # Verify first operation (Job 0, Op 0): M0:5, M2:4
    first_op = inst.jobs[0].operations[0]
    assert first_op.label == "J0_O0"
    assert first_op.eligible_machines == (0, 2)
    assert first_op.processing_time_for(0) == 5
    assert first_op.processing_time_for(2) == 4

    # Verify precedence pairs count = total_operations - num_jobs
    assert len(inst.precedence_pairs()) == 55 - 10


@pytest.mark.parametrize("name", ["mk01", "mk02", "mk03", "mk04", "mk05"])
def test_all_brandimarte_instances_validate(name: str) -> None:
    inst = load_brandimarte_instance(name)
    spec = KNOWN_BRANDIMARTE_SPECS[name]
    assert inst.num_jobs == spec["num_jobs"]
    assert inst.num_machines == spec["num_machines"]
    assert inst.total_operations == spec["total_operations"]
    assert inst.validation_report is not None
    assert inst.validation_report.passed is True

    df = inst.to_dataframe()
    assert len(df) == spec["total_operations"]


def test_detects_txt_json_mismatch(tmp_path: Path) -> None:
    src_json = Path(__file__).resolve().parent.parent / "Datasets" / "mk01.json"
    src_txt = Path(__file__).resolve().parent.parent / "Datasets" / "mk01.txt"

    data = json.loads(src_json.read_text(encoding="utf-8"))
    data["jobs"][0][0][0]["processing"] += 1

    bad_json = tmp_path / "mk01.json"
    bad_json.write_text(json.dumps(data), encoding="utf-8")
    (tmp_path / "mk01.txt").write_text(
        src_txt.read_text(encoding="utf-8"), encoding="utf-8"
    )

    with pytest.raises(ValueError, match="JSON vs TXT exact consistency"):
        load_fjsp_json(bad_json, validate=True)
