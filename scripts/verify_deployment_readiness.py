"""
Skrypt weryfikujący gotowość aplikacji do wdrożenia na Streamlit Community Cloud
oraz poprawne uruchomienie po restarcie ([GRZ-19]).

Zapisuje raport JSON w `data/processed/deployment_readiness_report.json`.

Uruchomienie:
    python scripts/verify_deployment_readiness.py
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import PROCESSED_DIR
from src.deployment_check import run_full_deployment_readiness_audit


def main() -> int:
    report = run_full_deployment_readiness_audit()
    out_path = PROCESSED_DIR / "deployment_readiness_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=== AUDYT GOTOWOŚCI WDROŻENIOWEJ [GRZ-19] ===")
    print(f"Plik wejściowy:                {report['entrypoint']}")
    print(f"Artefakty ({report['artifacts_check']['checked_count']} plików):       {'OK' if report['artifacts_check']['all_present'] else 'BRAKI'} ({report['artifacts_check']['total_size_mb']} MB)")
    print(f"Przenośność ścieżek:           {'OK' if report['paths_and_secrets_check']['paths_portable'] else 'BŁĄD'}")
    print(f"Sekrety poza publicznym kodem: {'OK' if report['paths_and_secrets_check']['secrets_outside_public_code'] else 'BŁĄD'}")
    print(f"Brak scrapingu/treningu w UI:  {'OK' if report['no_scraping_or_training_check']['no_scraping_or_network_imports_in_runtime'] else 'BŁĄD'}")
    print(f"Odtworzenie po restarcie:      {'OK' if report['restart_and_memory_check']['restart_recovery_verified'] else 'BŁĄD'}")
    print(f"Szczytowa alokacja RAM Python: {report['restart_and_memory_check']['python_heap_peak_mb']} MB (limit bezpieczeństwa < 250 MB)")
    print(f"Zapisano raport:               {out_path}")

    return 0 if report["all_checks_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
