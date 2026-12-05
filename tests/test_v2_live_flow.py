"""
Testy jednostkowe i integracyjne nowego przepływu v2:
- wyszukiwanie lokalizacji, współrzędnych i dopasowanie poligonów powiatów (`src/location_service.py`),
- adapter pogody live + 7-dniowej prognozy Open-Meteo, korekta sezonowo-termiczna,
  symulacja +7 dni i ranking 5 gatunków w okolicy (`src/live_weather.py`),
- spójność obu punktów wejścia (`app.py` v2 oraz zachowanego backupu `app_v1_classic.py`).
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
import sys
import unittest

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import PROCESSED_DIR
from src.data_loader import load_areas_geojson
from src.e2e_flow_verifier import check_app_has_no_undefined_globals
from src.features import index_weather_by_region_and_date
from src.live_weather import (
    MODELED_SPECIFIC_SPECIES,
    _load_areas_centroids,
    _parse_single_location_open_meteo,
    build_7day_area_simulation_timeline,
    build_species_opportunities_in_radius,
    build_weekly_regional_matrix_and_recommendations,
    compute_seasonal_thermal_guardrail,
    run_live_or_custom_forecast,
)
from src.location_service import resolve_user_location, suggest_places


def _build_mock_open_meteo_live_bundle(today_str: str = "2026-09-20") -> dict:
    """Buduje kompletny pakiet pogodowy (25 dni wstecz + 8 dni prognozy) dla 30 powiatów do testów."""
    today_dt = date.fromisoformat(today_str)
    start_dt = today_dt - timedelta(days=25)
    total_days = 25 + 8
    dates = [(start_dt + timedelta(days=i)).isoformat() for i in range(total_days)]

    hourly_times = [f"{d}T{h:02d}:00" for d in dates for h in range(24)]
    n_h = len(hourly_times)

    mock_payload = {
        "elevation": 215.0,
        "daily": {
            "time": dates,
            "temperature_2m_max": [18.5] * total_days,
            "temperature_2m_min": [9.5] * total_days,
            "temperature_2m_mean": [14.0] * total_days,
            "precipitation_sum": [3.2 if i % 2 == 0 else 0.4 for i in range(total_days)],
            "rain_sum": [3.2 if i % 2 == 0 else 0.4 for i in range(total_days)],
            "precipitation_hours": [4.0 if i % 2 == 0 else 0.5 for i in range(total_days)],
            "wind_speed_10m_max": [14.0] * total_days,
        },
        "hourly": {
            "time": hourly_times,
            "soil_temperature_0cm": [13.5] * n_h,
            "soil_temperature_6cm": [13.0] * n_h,
            "soil_moisture_0_to_1cm": [0.28] * n_h,
            "soil_moisture_1_to_3cm": [0.30] * n_h,
            "soil_moisture_3_to_9cm": [0.31] * n_h,
        },
    }

    areas = _load_areas_centroids()
    rows = []
    for a_meta in areas:
        rows.extend(_parse_single_location_open_meteo(a_meta, mock_payload, today_iso=today_str))

    df = pd.DataFrame(rows)
    w_lookup = index_weather_by_region_and_date(df)
    f_dates = {r["date"] for r in rows if r["is_forecast"]}
    return {
        "status": "LIVE_API",
        "is_live": True,
        "fetched_at_utc": "2026-09-20T06:00:00+00:00",
        "today_date": today_str,
        "min_date": dates[0],
        "max_date": dates[-1],
        "rows": rows,
        "weather_lookup": w_lookup,
        "forecast_dates_set": f_dates,
        "error": None,
    }


class TestV2LocationAndLiveForecastFlow(unittest.TestCase):
    def test_location_resolution_in_region_and_outside(self) -> None:
        loc_karpacz = resolve_user_location("Karpacz", allow_network=False)
        self.assertTrue(loc_karpacz.found)
        self.assertTrue(loc_karpacz.in_pilot_region)
        self.assertEqual(loc_karpacz.matched_area_id, "0206")

        loc_no_diacritics = resolve_user_location("boleslawiec", allow_network=False)
        self.assertTrue(loc_no_diacritics.found)
        self.assertTrue(loc_no_diacritics.in_pilot_region)
        self.assertEqual(loc_no_diacritics.matched_area_id, "0201")

        loc_coords = resolve_user_location("51.5297, 17.2714", allow_network=False)
        self.assertTrue(loc_coords.found)
        self.assertEqual(loc_coords.resolution_source, "COORDINATES")
        self.assertEqual(loc_coords.matched_area_id, "0213")

        loc_outside = resolve_user_location("Poznań", allow_network=False)
        self.assertTrue(loc_outside.found)
        self.assertFalse(loc_outside.in_pilot_region)
        self.assertTrue(loc_outside.matched_area_id.startswith("02"))

        loc_unknown = resolve_user_location("AtlantydaNieistniejaca999", allow_network=False)
        self.assertFalse(loc_unknown.found)
        self.assertEqual(loc_unknown.resolution_source, "FALLBACK_DEFAULT")
        self.assertIn("Wrocław", suggest_places("Wro"))

    def test_seasonal_thermal_guardrail(self) -> None:
        autumn_ok = compute_seasonal_thermal_guardrail(
            target_date_str="2025-10-19",
            soil_temp_c=11.5,
            temp_min_night_c=7.2,
            temp_min_lag_3d_c=6.5,
            frost_nights_7d=0,
        )
        self.assertEqual(autumn_ok["factor"], 1.0)
        self.assertFalse(autumn_ok["is_damped"])

        winter_cold = compute_seasonal_thermal_guardrail(
            target_date_str="2026-12-05",
            soil_temp_c=1.2,
            temp_min_night_c=-3.0,
            temp_min_lag_3d_c=-5.0,
            frost_nights_7d=5,
        )
        self.assertLessEqual(winter_cold["factor"], 0.05)
        self.assertTrue(winter_cold["is_damped"])

    def test_7day_simulation_and_species_opportunities(self) -> None:
        _, areas_by_id = load_areas_geojson(PROCESSED_DIR / "areas.geojson")
        mock_bundle = _build_mock_open_meteo_live_bundle("2026-09-20")

        # Symulacja na +5 dni w przód (2026-09-25): 5 dni okna 21d pochodzi z prognozy NWP
        res_plus5 = run_live_or_custom_forecast(
            target_date="2026-09-25",
            origin_lat=51.2630,
            origin_lon=15.5651,
            radius_km=80.0,
            species_filter="all",
            prediction_engine="ML_MODEL",
            apply_seasonal_guardrail=True,
            areas_by_id=areas_by_id,
            weather_bundle=mock_bundle,
        )
        self.assertTrue(res_plus5["uses_weather_forecast"])
        self.assertEqual(res_plus5["forecast_weather_days_in_21d"], 5)
        self.assertEqual(len(res_plus5["records"]), 30)

        rec_0201 = res_plus5["records_by_area"]["0201"]
        self.assertTrue(rec_0201["is_available"])
        self.assertGreater(rec_0201["predicted_yield_pcs_per_h"], 0.0)
        self.assertEqual(len(rec_0201["species_breakdown"]), len(MODELED_SPECIFIC_SPECIES))

        opps = build_species_opportunities_in_radius(res_plus5, home_area_id="0201")
        self.assertEqual(len(opps), 5)
        self.assertTrue(all(o["best_yield_pcs_per_h"] is not None for o in opps))

        timeline = build_7day_area_simulation_timeline(
            area_id="0201",
            start_date_str="2026-09-20",
            days_ahead=7,
            species_filter="podgrzybek_brunatny",
            areas_by_id=areas_by_id,
            weather_bundle=mock_bundle,
        )
        self.assertEqual(len(timeline), 8)
        self.assertEqual(timeline[0]["rel_label"], "Dziś")
        self.assertEqual(timeline[1]["rel_label"], "Jutro")
        self.assertEqual(timeline[7]["rel_label"], "+7 dni")
        self.assertEqual(timeline[7]["forecast_days_in_window"], 7)
        self.assertTrue(all(t["is_available"] for t in timeline))

        weekly = build_weekly_regional_matrix_and_recommendations(
            start_date_str="2026-09-20",
            origin_lat=51.2630,
            origin_lon=15.5651,
            radius_km=80.0,
            species_filter="podgrzybek_brunatny",
            areas_by_id=areas_by_id,
            weather_bundle=mock_bundle,
            days_ahead=7,
        )
        self.assertGreater(weekly["in_radius_counties_count"], 3)
        self.assertIsNotNone(weekly["best_overall_trip"])
        self.assertIsNotNone(weekly["best_weekend_trip"])
        self.assertTrue(weekly["best_weekend_trip"]["is_weekend"])
        self.assertGreater(len(weekly["matrix_rows"]), 0)
        self.assertEqual(len(weekly["day_columns"]), 8)

    def test_v1_backup_and_v2_entrypoints_integrity(self) -> None:
        v2_app = ROOT_DIR / "app.py"
        v1_classic = ROOT_DIR / "app_v1_classic.py"
        backup_app = ROOT_DIR / "backup_v1" / "app.py"
        restore_ps1 = ROOT_DIR / "backup_v1" / "restore_v1.ps1"

        self.assertTrue(v2_app.exists())
        self.assertTrue(v1_classic.exists())
        self.assertTrue(backup_app.exists())
        self.assertTrue(restore_ps1.exists())

        self.assertTrue(check_app_has_no_undefined_globals(v2_app)["passed"])
        self.assertTrue(check_app_has_no_undefined_globals(v1_classic)["passed"])


if __name__ == "__main__":
    unittest.main()
