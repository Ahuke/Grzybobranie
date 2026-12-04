#!/usr/bin/env python3
"""
Skrypt wykonujący weryfikację wszystkich 10 scenariuszy przepływu użytkownika ([GRZ-23])
i zapisujący raport w `data/processed/e2e_scenarios_report.json`.

Uruchomienie:
    python scripts/verify_user_flow_grz23.py
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import PROCESSED_DIR
from src.e2e_flow_verifier import run_all_user_flow_scenarios


def main() -> int:
    report = run_all_user_flow_scenarios()
    out_path = PROCESSED_DIR / "e2e_scenarios_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=== WERYFIKACJA PRZEPŁYWU UŻYTKOWNIKA [GRZ-23] ===")
    for sc in report["scenarios"]:
        mark = "OK" if sc["passed"] else "BŁĄD"
        print(f"[{mark}] {sc['scenario_id']}: {sc['name']}")
        print(f"       -> {sc['summary']}")
    print(
        f"Podsumowanie: {report['passed_scenarios']}/{report['total_scenarios']} scenariuszy zaliczonych. "
        f"Raport: {out_path}"
    )
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
