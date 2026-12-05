#!/usr/bin/env python3
"""
Skrypt CLI do pobierania i weryfikacji na żywo bieżącej pogody (35 dni wstecz + 7 dni prognozy)
oraz geokodowania z Open-Meteo API dla wszystkich 30 powiatów Dolnego Śląska.

Użycie:
    python scripts/fetch_live_weather.py
"""

from __future__ import annotations

from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.live_weather import fetch_live_and_forecast_weather
from src.location_service import resolve_user_location


def main() -> int:
    print("1. Pobieranie aktualnej pogody i 7-dniowej prognozy Open-Meteo dla 30 powiatów...")
    bundle = fetch_live_and_forecast_weather(force_refresh=True, timeout_s=15.0)
    print(f"   Status:       {bundle['status']}")
    print(f"   Data dziś:    {bundle['today_date']}")
    print(f"   Zakres dat:   {bundle['min_date']} .. {bundle['max_date']}")
    print(f"   Liczba wierszy live: {len(bundle['rows'])}")
    print(f"   Dni prognozy NWP:    {sorted(bundle['forecast_dates_set'])}")
    if bundle.get("error"):
        print(f"   Błąd / uwaga: {bundle['error']}")
        return 1

    print("\n2. Test geokodowania online Open-Meteo dla mniejszej miejscowości (np. 'Srebrna Góra' / 'Zagórze Śląskie')...")
    loc = resolve_user_location("Zagórze Śląskie", allow_network=True)
    print(f"   Rozpoznano:   {loc.display_name} ({loc.lat}, {loc.lon}) -> {loc.matched_area_name} [{loc.resolution_source}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
