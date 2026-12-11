#!/usr/bin/env python3
"""Verify the packaged 20-run PSO strict-zero adapter closure records.

The script checks raw file hashes and consistency across the raw JSON, the
aggregate JSON, and the CSV. It does not rerun the optimizer or independently
certify the checker implementation. Empty semantic event traces do not provide
a full candidate-lifecycle audit.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import importlib.util
import io
import json
import sys
import tempfile
import zipfile
from pathlib import Path


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fail(message: str) -> None:
    raise SystemExit(f"FAIL: {message}")


def find_package_root(script_path: Path, requested_root: Path | None) -> Path:
    if requested_root is not None:
        return requested_root.resolve()
    script_dir = script_path.resolve().parent
    return script_dir.parent if script_dir.name == "scripts" else script_dir


def load_records(root: Path, temp_root: Path):
    """Load PSO records from flat files or the nested v2 archive in v3."""
    flat_paths = (
        root / "PSO_StrictZero_Audit_Summary.json",
        root / "PSO_StrictZero_Audit_Summary.csv",
        root / "PSO_StrictZero_Audit_Raw_20Runs.zip",
    )
    if all(path.is_file() for path in flat_paths):
        return flat_paths

    # An extracted v3 archive exposes the nested v2 ZIP directly.  A flat
    # submission package instead places the v3 ZIP beside this script.
    nested_path = root / "data" / "Frozen_BBOB_Review_Archive_v2.zip"
    v3_path = root / "Frozen_BBOB_Review_Archive_v3.zip"
    if nested_path.is_file():
        nested_bytes = nested_path.read_bytes()
    elif v3_path.is_file():
        with zipfile.ZipFile(v3_path) as v3_archive:
            if v3_archive.testzip() is not None:
                fail("v3 ZIP integrity check failed")
            nested_name = "data/Frozen_BBOB_Review_Archive_v2.zip"
            try:
                nested_bytes = v3_archive.read(nested_name)
            except KeyError:
                fail(f"v3 archive lacks {nested_name}")
    else:
        fail("flat PSO files and v3 nested archive are both missing")

    with zipfile.ZipFile(io.BytesIO(nested_bytes)) as v2_archive:
        prefix = "pso_strict_zero/"
        required = (
            prefix + "PSO_StrictZero_Audit_Summary.json",
            prefix + "PSO_StrictZero_Audit_Summary.csv",
            prefix + "PSO_StrictZero_Audit_Raw_20Runs.zip",
        )
        for member in required:
            try:
                data = v2_archive.read(member)
            except KeyError:
                fail(f"nested v2 archive lacks {member}")
            (temp_root / Path(member).name).write_bytes(data)

    return tuple(temp_root / Path(name).name for name in required)


def load_live_checker(root: Path, temp_root: Path):
    """Load audit_csa_compliance from the adjacent v3 archive's exact source."""
    code_path = root / "code" / "safe_llm_saea" / "csa_protocol.py"
    if not code_path.is_file():
        v3_path = root / "Frozen_BBOB_Review_Archive_v3.zip"
        if v3_path.is_file():
            with zipfile.ZipFile(v3_path) as archive:
                member = "code/safe_llm_saea/csa_protocol.py"
                try:
                    code = archive.read(member)
                except KeyError:
                    fail(f"v3 archive lacks {member}")
            package_dir = temp_root / "code" / "safe_llm_saea"
            package_dir.mkdir(parents=True, exist_ok=True)
            code_path = package_dir / "csa_protocol.py"
            code_path.write_bytes(code)
        else:
            code_path = root / "safe_llm_saea" / "csa_protocol.py"
            if not code_path.is_file():
                fail("cannot locate checker source in code/, adjacent v3 archive, or repository package")

    module_name = "_csa_protocol_verifier"
    spec = importlib.util.spec_from_file_location(module_name, code_path)
    if spec is None or spec.loader is None:
        fail(f"cannot load CSA checker source: {code_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    expected_source = code_path.resolve()
    loaded_source = Path(module.__file__).resolve()
    if loaded_source != expected_source:
        fail(f"loaded checker from unexpected path: {loaded_source}")
    return module.audit_csa_compliance


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=None)
    args = parser.parse_args()
    root = find_package_root(Path(__file__), args.directory)
    with tempfile.TemporaryDirectory(prefix="pso_strict_zero_verify_") as temp_name:
        temp_root = Path(temp_name)
        summary_path, csv_path, archive_path = load_records(root, temp_root)
        audit_csa_compliance = load_live_checker(root, temp_root)

        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        runs = summary.get("runs", [])
        if len(runs) != 20 or len({row["run_id"] for row in runs}) != 20:
            fail("summary must contain 20 unique runs")

        archive_digest = sha256(archive_path.read_bytes())
        sidecar_path = archive_path.with_suffix(archive_path.suffix + ".sha256")
        if sidecar_path.exists():
            expected = sidecar_path.read_text(encoding="ascii").split()[0]
            if archive_digest.lower() != expected.lower():
                fail("raw ZIP SHA-256 does not match its sidecar")

        raw_by_run = {}
        with zipfile.ZipFile(archive_path) as archive:
            members = [name for name in archive.namelist() if name.endswith("/pso_strict-zero.json")]
            if len(members) != 20:
                fail(f"expected 20 raw JSON files, found {len(members)}")
            for name in members:
                data = archive.read(name)
                record = json.loads(data)
                run_id = name.rsplit("/runs/", 1)[-1].split("/", 1)[0]
                if run_id in raw_by_run:
                    fail(f"duplicate raw run ID: {run_id}")
                raw_by_run[run_id] = (record, sha256(data))

        with csv_path.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        csv_by_run = {row["run_id"]: row for row in rows}
        if len(rows) != 20 or len(csv_by_run) != 20:
            fail("CSV must contain 20 unique runs")

        live_results = []
        for row in runs:
            run_id = row["run_id"]
            if run_id not in raw_by_run or run_id not in csv_by_run:
                fail(f"run {run_id} is absent from the raw archive or CSV")
            record, file_digest = raw_by_run[run_id]
            csv_row = csv_by_run[run_id]
            if file_digest != row["source_file_sha256"]:
                fail(f"raw file SHA-256 mismatch for {run_id}")
            fields = ("seed", "max_fes", "evaluations_used", "semantic_evaluations")
            for field in fields:
                values = (int(record[field]), int(row[field]), int(csv_row[field]))
                if not values[0] == values[1] == values[2]:
                    fail(f"{field} differs across files for {run_id}")
            for field in ("trajectory_sha256", "protocol_sha256"):
                if not record[field] == row[field] == csv_row[field]:
                    fail(f"{field} differs across files for {run_id}")
            if record.get("algorithm") != "CSA-wrapped PSO" or record.get("policy") != "strict-zero":
                fail(f"unexpected algorithm/policy for {run_id}")
            if record.get("strict_zero_call") is not True:
                fail(f"strict-zero flag is false for {run_id}")
            if record.get("csa_trace") != []:
                fail(f"expected the retained strict-zero trace to be empty for {run_id}")
            if int(record["semantic_evaluations"]) != 0 or int(record["evaluations_used"]) != 200:
                fail(f"evaluation totals do not meet the recorded protocol for {run_id}")
            resource = record.get("resource_audit", {})
            if resource.get("expected") != resource.get("observed"):
                fail(f"expected/observed resource ledger mismatch for {run_id}")

            live = audit_csa_compliance(record)
            live_results.append(live)
            if not (live.get("csa_compliant") is True
                    and live.get("zero_call_closure") is True
                    and live.get("resource_consistency") is True
                    and not live.get("violations")):
                fail(f"live CSA checker failed for {run_id}: {live}")
            if live != record.get("compliance"):
                fail(f"live CSA checker result differs from stored compliance field for {run_id}")
            if not (row["zero_call_closure"] and row["csa_compliant"] and row["resource_consistent"]):
                fail(f"summary audit flags failed for {run_id}")

    expected_aggregates = {
        "runs": 20,
        "runs_with_200_evaluations": 20,
        "runs_with_zero_semantic_evaluations": 20,
        "zero_call_closure_pass": 20,
        "CSA_compliance_pass": 20,
        "runs_without_reported_violations": 20,
        "resource_ledger_consistent": 20,
    }
    for key, expected in expected_aggregates.items():
        if summary.get("aggregate", {}).get(key) != expected:
            fail(f"aggregate {key} should be {expected}")

    empty_traces = sum(record.get("csa_trace") == [] for record, _ in raw_by_run.values())
    print("Raw PSO records:        20")
    print("Live CSA checker:       20/20 PASS")
    print("Zero-call closure:      20/20 PASS")
    print("Resource consistency:   20/20 PASS")
    print("Reported violations:    0")
    print(f"Empty csa_trace records: {empty_traces}/20")
    print("Scope: strict-zero adapter closure and resource consistency.")
    print("Not a full event-level lifecycle audit or paired native/strict-zero trajectory test.")
    print(f"Raw archive SHA-256: {archive_digest}")


if __name__ == "__main__":
    main()
