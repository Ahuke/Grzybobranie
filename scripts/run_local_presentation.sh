#!/usr/bin/env bash
set -euo pipefail

# Lokalny skrypt awaryjny (Plan B) uruchamiajacy aplikacje "Gdzie na grzyby?" na macOS/Linux [GRZ-19, GRZ-24]
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${ROOT_DIR}"

PYTHON_BIN="python3"
if [[ -x "${ROOT_DIR}/.venv/bin/python" ]]; then
    PYTHON_BIN="${ROOT_DIR}/.venv/bin/python"
fi

echo "=== [GRZ-24] Weryfikacja gotowosci artefaktow przed uruchomieniem lokalnym ==="
"${PYTHON_BIN}" scripts/verify_deployment_readiness.py

echo ""
echo "=== Uruchamianie aplikacji Streamlit pod adresem http://localhost:8501 ==="
if [[ -x "${ROOT_DIR}/.venv/bin/streamlit" ]]; then
    exec "${ROOT_DIR}/.venv/bin/streamlit" run app.py
else
    exec "${PYTHON_BIN}" -m streamlit run app.py
fi
