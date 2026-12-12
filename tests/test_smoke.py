"""
Testy dymne (smoke tests) szkieletu aplikacji, kontraktu danych ([GRZ-02]),
granic regionu i wektorowej próbki leśnej BDL ([GRZ-05]), audytu ([GRZ-06]),
potoku raportów ([GRZ-07]), łączenia przestrzennego ([GRZ-08]), pogody ([GRZ-09]),
zbioru cech Point-in-Time ([GRZ-10]), EDA ([GRZ-11]), eksploracji w Streamlit ([GRZ-12])
oraz protokołu ewaluacji ([GRZ-13]).

Uruchomienie:
    pytest -v
    lub:
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import copy
from pathlib import Path
import sys
import unittest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import (
    ABUNDANCE_CLASSES,
    OBSERVATION_SPECIES_FILTER_LABELS,
    PILOT_REGION,
    PROCESSED_DIR,
    REFERENCE_CITIES,
    SPECIES_LABELS,
)
from src.data_loader import (
    filter_real_observations_and_aggregate_by_county,
    load_areas_geojson,
    load_dataset_bundle,
    load_real_observations_bundle,
    load_reports_csv,
    load_sprint1_audit_samples,
    load_weather_csv,
    verify_record_against_source_tables,
)
from src.geo_utils import (
    build_precise_report_points_layer_data,
    enrich_bdl_stands_geojson,
    enrich_geojson_with_predictions,
    enrich_geojson_with_real_observations,
    haversine_km,
)


class TestAppSkeletonAndRegionSmoke(unittest.TestCase):
    def test_region_configuration(self) -> None:
        self.assertEqual(PILOT_REGION.voivodeship_id, "02")
        self.assertIn("dolnośląskie", PILOT_REGION.voivodeship_name.lower())
        self.assertEqual(PILOT_REGION.spatial_key_name, "area_id")
        self.assertGreaterEqual(len(REFERENCE_CITIES), 5)
        self.assertIn("all", SPECIES_LABELS)
        self.assertIn("WYSYP", ABUNDANCE_CLASSES)

    def test_demo_bundle_loading_and_contract_rules(self) -> None:
        bundle = load_dataset_bundle("demo")
        self.assertEqual(bundle.env_mode, "demo")
        self.assertFalse(bundle.is_fallback_to_demo)

        # Sprawdzenie obecności wszystkich 30 rzeczywistych powiatów woj. dolnośląskiego (TERYT 02)
        self.assertEqual(len(bundle.areas_by_id), 30)
        self.assertIn("0201", bundle.areas_by_id)
        self.assertIn("0264", bundle.areas_by_id)
        for area_id, props in bundle.areas_by_id.items():
            self.assertEqual(len(area_id), 4)
            self.assertTrue(area_id.startswith("02"))
            self.assertTrue(props.get("is_demo"))

        # Sprawdzenie rozróżnienia NULL (None) vs 0.0 w raportach demo
        reports_by_id = {r["report_id"]: r for r in bundle.reports}
        rep_011 = reports_by_id["DEMO_REP_011"]
        self.assertEqual(rep_011["yield_pcs_per_h"], 0.0)
        self.assertIsNone(rep_011["dominant_species"])
        self.assertIsNone(rep_011["worminess_pct"])

        # Sprawdzenie rozróżnienia NULL vs 0.0 w pogodzie demo
        w_0264 = [
            w for w in bundle.weather if w["area_id"] == "0264" and w["date"] == "2026-10-31"
        ][0]
        self.assertEqual(w_0264["precip_mm_1d"], 0.0)
        self.assertIsNone(w_0264["soil_moisture_0_7cm_m3m3"])

    def test_prod_fallback_to_demo_when_processed_incomplete(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as empty_dir:
            bundle = load_dataset_bundle("prod", processed_dir=Path(empty_dir))
            self.assertEqual(bundle.env_mode, "demo")
            self.assertTrue(bundle.is_fallback_to_demo)

        # Po wygenerowaniu data/processed/predictions.csv ([GRZ-16]) tryb prod działa w pełni bez fallbacku
        prod_bundle = load_dataset_bundle("prod")
        self.assertEqual(prod_bundle.env_mode, "prod")
        self.assertFalse(prod_bundle.is_fallback_to_demo)
        self.assertGreater(len(prod_bundle.predictions), 1000)
        self.assertTrue(all(not p["is_demo"] for p in prod_bundle.predictions))

    def test_real_region_boundaries_and_crs_grz05(self) -> None:
        """Weryfikuje rzeczywiste granice 30 powiatów w EPSG:4326 ([GRZ-05])."""
        prod_areas_path = PROCESSED_DIR / "areas.geojson"
        self.assertTrue(prod_areas_path.exists())
        geojson_data, areas_by_id = load_areas_geojson(prod_areas_path)

        self.assertEqual(len(areas_by_id), 30)
        meta = geojson_data.get("metadata", {})
        self.assertIn("EPSG:4326", meta.get("crs_storage", ""))
        self.assertIn("EPSG:2180", meta.get("crs_metric_calculations", ""))
        self.assertEqual(meta.get("retrieved_at"), "2026-11-08")

        # Suma powierzchni 30 powiatów Dolnego Śląska (~19 941.7 km2)
        total_km2 = sum(float(p["total_area_km2"]) for p in areas_by_id.values())
        self.assertGreater(total_km2, 19800.0)
        self.assertLess(total_km2, 20100.0)

        # Weryfikacja, że geometrie są rzeczywistymi wielokątami, a nie prostokątami (min. kilkanaście punktów)
        feat_0201 = [
            f for f in geojson_data["features"] if f["properties"]["area_id"] == "0201"
        ][0]
        ring_0201 = feat_0201["geometry"]["coordinates"][0]
        self.assertGreater(len(ring_0201), 15)
        self.assertFalse(feat_0201["properties"]["is_demo"])

    def test_bdl_vector_sample_and_analytical_aggregation_grz05(self) -> None:
        """Weryfikuje wektorową próbkę 105 wydzieleń BDL i tabelę agregacji GeoPandas ([GRZ-05])."""
        samples = load_sprint1_audit_samples()
        self.assertEqual(len(samples["reports_audit"]), 52)
        self.assertEqual(len(samples["weather_sample"]), 210)
        self.assertEqual(len(samples["bdl_stands_sample"]), 105)
        self.assertEqual(len(samples["bdl_powiaty_agg"]), 7)

        bdl_geojson = samples["bdl_stands_geojson"]
        self.assertIsNotNone(bdl_geojson)
        self.assertEqual(len(bdl_geojson["features"]), 105)
        self.assertEqual(bdl_geojson["metadata"]["forest_stands_count"], 74)
        self.assertEqual(bdl_geojson["metadata"]["bdl_validity_year"], 2026)

        enriched_bdl = enrich_bdl_stands_geojson(bdl_geojson)
        self.assertIsNotNone(enriched_bdl)
        first_props = enriched_bdl["features"][0]["properties"]
        self.assertIn("Wydzielenie BDL:", first_props["tooltip_header"])
        self.assertIn("arodes_int_num", first_props)

    def test_missing_bdl_does_not_block_region_display_grz05(self) -> None:
        """
        Weryfikuje warunek #5 [GRZ-05]:
        Brak atrybutów BDL (wszystkie pola BDL = None) oraz brak warstwy wydzieleń BDL
        nie blokują wyświetlenia granic regionu i wyliczenia zestawienia powiatów.
        """
        bundle = load_dataset_bundle("demo")
        stripped_geojson = copy.deepcopy(bundle.areas_geojson)
        for feat in stripped_geojson["features"]:
            props = feat["properties"]
            props["forest_cover_pct"] = None
            props["pine_share_pct"] = None
            props["oak_beech_share_pct"] = None
            props["spruce_share_pct"] = None
            props["mean_stand_age_years"] = None
            props["dominant_moisture_type"] = None
            props["has_bdl_stand_data"] = False
            props["bdl_sample_stands_count"] = 0

        enriched_pred = enrich_geojson_with_predictions(
            stripped_geojson, {}, color_mode="predictions"
        )
        enriched_region = enrich_geojson_with_predictions(
            stripped_geojson, {}, color_mode="region_bdl"
        )
        self.assertEqual(len(enriched_pred["features"]), 30)
        self.assertEqual(len(enriched_region["features"]), 30)

        p0 = enriched_region["features"][0]["properties"]
        self.assertEqual(p0["pine_share_pct_label"], "NULL (brak BDL)")
        self.assertEqual(p0["dominant_moisture_label"], "NULL (brak BDL)")
        self.assertEqual(len(p0["fill_color"]), 4)
        self.assertIsNone(enrich_bdl_stands_geojson(None))

    def test_haversine_and_geojson_enrichment(self) -> None:
        wroclaw_lat, wroclaw_lon = REFERENCE_CITIES["Wrocław (centrum regionu)"]
        dist_self = haversine_km(wroclaw_lat, wroclaw_lon, wroclaw_lat, wroclaw_lon)
        self.assertEqual(dist_self, 0.0)

        bundle = load_dataset_bundle("demo")
        mock_records = {
            "0201": {
                "in_radius": True,
                "abundance_class": "WYSYP",
                "predicted_yield_pcs_per_h": 41.2,
                "confidence_score": 0.92,
                "distance_km": 103.5,
                "habitat_match_note": "Test",
            }
        }
        enriched = enrich_geojson_with_predictions(bundle.areas_geojson, mock_records)
        feat_0201 = [
            f
            for f in enriched["features"]
            if f["properties"]["area_id"] == "0201"
        ][0]
        self.assertEqual(
            feat_0201["properties"]["fill_color"],
            ABUNDANCE_CLASSES["WYSYP"]["rgba"],
        )
        self.assertEqual(feat_0201["properties"]["predicted_yield_label"], "41.2 szt./h")

    def test_data_audit_and_contract_approval_grz06(self) -> None:
        """
        Weryfikuje warunki ukończenia [GRZ-06]:
        - istnienie i kompletność docs/data_audit.md,
        - zatwierdzenie docs/data_contract.md i docs/mvp.md (usunięcie [DO WERYFIKACJI]).
        """
        docs_dir = ROOT_DIR / "docs"
        audit_path = docs_dir / "data_audit.md"
        contract_path = docs_dir / "data_contract.md"
        mvp_path = docs_dir / "mvp.md"

        self.assertTrue(audit_path.exists(), "Brak pliku docs/data_audit.md")
        audit_text = audit_path.read_text(encoding="utf-8")

        # Kluczowe elementy wymagane w [GRZ-06]
        self.assertIn("predicted_yield_pcs_per_h", audit_text)
        self.assertIn("area_id", audit_text)
        self.assertIn("Temporal Split", audit_text)
        self.assertIn("Macro-F1", audit_text)
        self.assertIn("Brak wpisu", audit_text)
        self.assertIn("Point-in-Time Correctness", audit_text)
        self.assertIn("Jawny Wskaźnik Warunków", audit_text)
        self.assertIn("Osoba A", audit_text)
        self.assertIn("Osoba B", audit_text)

        contract_text = contract_path.read_text(encoding="utf-8")
        mvp_text = mvp_path.read_text(encoding="utf-8")
        self.assertNotIn("[DO WERYFIKACJI]", contract_text)
        self.assertNotIn("[DO WERYFIKACJI]", mvp_text)
        self.assertIn("Wersja 2.0", contract_text)
        self.assertIn("Wersja 2.0", mvp_text)

    def test_reports_dataset_parquet_and_csv_grz07(self) -> None:
        """
        Weryfikuje zbiór obserwacji [GRZ-07]:
        - obecność i spójność `data/processed/reports.parquet`, `data/processed/reports.csv`
          oraz `data/processed/reports_quality_report.json`,
        - stabilne identyfikatory `DG...`, ślad pochodzenia (`source_url`, `place_id`),
        - brak ujemnych lub zerowych czasów zbioru (`harvest_duration_h > 0`),
        - oznaczenie i odfiltrowanie wpisów wykluczonych (`518` ogółem -> `513` VALID w CSV).
        """
        import json
        import pandas as pd

        parquet_path = PROCESSED_DIR / "reports.parquet"
        csv_path = PROCESSED_DIR / "reports.csv"
        quality_path = PROCESSED_DIR / "reports_quality_report.json"

        self.assertTrue(parquet_path.exists())
        self.assertTrue(csv_path.exists())
        self.assertTrue(quality_path.exists())

        df_parquet = pd.read_parquet(parquet_path)
        self.assertEqual(len(df_parquet), 518)
        self.assertEqual(df_parquet["report_id"].nunique(), 518)
        self.assertTrue(df_parquet["report_id"].str.startswith("DG").all())
        self.assertTrue(df_parquet["source_url"].str.startswith("https://www.grzyby.pl/").all())
        self.assertFalse(df_parquet["is_demo"].any())

        # Czas zbioru (gdy podany) musi być dodatni (> 0.0)
        durations = df_parquet["harvest_duration_h"].dropna()
        self.assertGreater(len(durations), 100)
        self.assertTrue((durations > 0.0).all())

        # Weryfikacja wykluczonych i poprawnych rekordów
        valid_df = df_parquet[df_parquet["is_valid_for_training"]]
        self.assertEqual(len(valid_df), 513)

        csv_rows = load_reports_csv(csv_path)
        self.assertEqual(len(csv_rows), 513)
        self.assertTrue(all(not r["is_demo"] for r in csv_rows))
        self.assertTrue(all(r["area_id"].startswith("02") and len(r["area_id"]) == 4 for r in csv_rows))
        self.assertTrue(all(r["yield_pcs_per_h"] is not None and r["yield_pcs_per_h"] >= 0.0 for r in csv_rows))

        q_report = json.loads(quality_path.read_text(encoding="utf-8"))
        self.assertEqual(q_report["funnel_stages"]["stage_1_raw_extracted_from_9_weeks"], 518)
        self.assertEqual(q_report["funnel_stages"]["stage_5_valid_for_training_in_reports_csv"], 513)
        self.assertEqual(q_report["regional_coverage"]["covered_powiats_count"], 28)

    def test_spatial_features_and_no_false_precision_grz08(self) -> None:
        """
        Weryfikuje przetwarzanie przestrzymy [GRZ-08]:
        - obecność i schemat `data/processed/forest_features.parquet` i `.csv` z kluczem region_id,
        - obecność klucza region_id w `data/processed/areas.geojson`,
        - jawną klasyfikację precyzji w `reports_spatial.parquet` (point_precise vs county_aggregate),
        - brak pozornej dokładności dla raportów powiatowych (point_represents_specific_forest=False),
        - brak multiplikacji wierszy (współczynnik = 1.0; 518 wejściowych -> 518 wyjściowych),
        - brak nieprzypisanych lokalizacji (unassigned == 0).
        """
        import json
        import pandas as pd

        forest_parquet = PROCESSED_DIR / "forest_features.parquet"
        forest_csv = PROCESSED_DIR / "forest_features.csv"
        reports_spatial_parquet = PROCESSED_DIR / "reports_spatial.parquet"
        reports_spatial_csv = PROCESSED_DIR / "reports_spatial.csv"
        spatial_quality_path = PROCESSED_DIR / "spatial_quality_report.json"
        areas_path = PROCESSED_DIR / "areas.geojson"

        self.assertTrue(forest_parquet.exists())
        self.assertTrue(forest_csv.exists())
        self.assertTrue(reports_spatial_parquet.exists())
        self.assertTrue(reports_spatial_csv.exists())
        self.assertTrue(spatial_quality_path.exists())

        # 1. Sprawdzenie tabeli forest_features (30 powiatów Dolnego Śląska)
        df_forest = pd.read_parquet(forest_parquet)
        self.assertEqual(len(df_forest), 30)
        self.assertIn("region_id", df_forest.columns)
        self.assertIn("area_id", df_forest.columns)
        self.assertTrue(df_forest["region_id"].str.startswith("02").all())
        self.assertEqual(df_forest["region_id"].nunique(), 30)

        # 2. Sprawdzenie obecności region_id w areas.geojson
        areas_data, areas_by_id = load_areas_geojson(areas_path)
        self.assertEqual(len(areas_by_id), 30)
        for feat in areas_data["features"]:
            self.assertIn("region_id", feat["properties"])
            self.assertEqual(feat["properties"]["region_id"], feat["properties"]["area_id"])

        # 3. Sprawdzenie reports_spatial i niezmiennika braku multiplikacji
        df_spatial = pd.read_parquet(reports_spatial_parquet)
        self.assertEqual(len(df_spatial), 518)  # Dokładnie 1:1 z reports.parquet
        self.assertEqual(df_spatial["report_id"].nunique(), 518)

        # 4. Sprawdzenie eliminacji pozornej dokładności (false precision)
        self.assertIn("spatial_precision", df_spatial.columns)
        self.assertIn("point_represents_specific_forest", df_spatial.columns)

        county_agg = df_spatial[df_spatial["spatial_precision"] == "county_aggregate"]
        self.assertEqual(len(county_agg), 34)
        self.assertTrue((county_agg["point_represents_specific_forest"] == False).all())
        self.assertTrue(county_agg["is_county_aggregate"].all())

        point_precise = df_spatial[df_spatial["spatial_precision"] == "point_precise"]
        self.assertEqual(len(point_precise), 484)
        self.assertTrue((point_precise["point_represents_specific_forest"] == True).all())
        self.assertFalse(point_precise["is_county_aggregate"].any())

        # 5. Sprawdzenie braku nieprzypisanych lokalizacji i poprawności odległości metrycznych
        self.assertTrue(df_spatial["region_id"].notna().all())
        self.assertTrue((df_spatial["region_id"] != "").all())
        self.assertTrue(df_spatial["distance_to_county_centroid_km"].notna().all())
        self.assertTrue((df_spatial["distance_to_county_centroid_km"] >= 0.0).all())

        # 6. Sprawdzenie pliku CSV dla zbioru treningowego (dokładnie 513 rekordów)
        df_spatial_csv = pd.read_csv(reports_spatial_csv)
        self.assertEqual(len(df_spatial_csv), 513)

        # 7. Weryfikacja raportu jakości
        sq_report = json.loads(spatial_quality_path.read_text(encoding="utf-8"))
        self.assertEqual(sq_report["multiplication_invariants"]["multiplication_factor"], 1.0)
        self.assertTrue(sq_report["multiplication_invariants"]["has_1_to_1_integrity"])
        self.assertEqual(sq_report["precision_breakdown"]["unassigned_count"], 0)

    def test_pilot_weather_complete_and_no_missing_days_grz09(self) -> None:
        """
        Weryfikuje pełny zbiór pogodowy [GRZ-09]:
        - obecność i schemat `weather.parquet`, `weather.csv`, `weather_daily.parquet`
          oraz `weather_quality_report.json`,
        - unikalność klucza (area_id, date) dla wszystkich 2910 rekordów,
        - pokrycie 30 powiatów Dolnego Śląska przez 97 kolejnych dni (2025-08-01 .. 2025-11-05),
        - 0 brakujących dni w szeregach czasowych,
        - 31 dni zapasu historii przed 2025-09-01 (w 100% wyliczone okno precip_lag_21d_mm),
        - poprawność wczytywania przez loader kontraktu danych `load_weather_csv`.
        """
        import json
        import pandas as pd

        weather_parquet = PROCESSED_DIR / "weather.parquet"
        weather_csv = PROCESSED_DIR / "weather.csv"
        weather_daily_parquet = PROCESSED_DIR / "weather_daily.parquet"
        weather_quality_path = PROCESSED_DIR / "weather_quality_report.json"

        self.assertTrue(weather_parquet.exists())
        self.assertTrue(weather_csv.exists())
        self.assertTrue(weather_daily_parquet.exists())
        self.assertTrue(weather_quality_path.exists())

        # 1. Weryfikacja liczby wierszy i unikalności klucza głównego (30 powiatów x 97 dni)
        df_weather = pd.read_parquet(weather_parquet)
        self.assertEqual(len(df_weather), 2910)
        self.assertEqual(df_weather["area_id"].nunique(), 30)
        self.assertTrue(df_weather["area_id"].str.startswith("02").all())

        unique_keys = df_weather[["area_id", "date"]].drop_duplicates()
        self.assertEqual(len(unique_keys), 2910)

        # 2. Zakres dat i zapas historii
        self.assertEqual(df_weather["date"].min(), "2025-08-01")
        self.assertEqual(df_weather["date"].max(), "2025-11-05")
        self.assertEqual(df_weather["date"].nunique(), 97)

        # Na dzień pierwszych raportów (2025-09-01) precip_lag_21d_mm musi być w pełni wyliczony
        sep01_records = df_weather[df_weather["date"] == "2025-09-01"]
        self.assertEqual(len(sep01_records), 30)
        self.assertTrue(sep01_records["precip_lag_21d_mm"].notna().all())
        self.assertTrue((sep01_records["precip_lag_21d_mm"] >= 0.0).all())

        # 3. Weryfikacja wczytywania przez moduł produkcyjny src/data_loader.py
        loaded_csv_rows = load_weather_csv(weather_csv)
        self.assertEqual(len(loaded_csv_rows), 2910)
        self.assertTrue(all(not r["is_demo"] for r in loaded_csv_rows))
        self.assertTrue(all(r["area_id"].startswith("02") for r in loaded_csv_rows))

        # 4. Sprawdzenie surowego zbioru weather_daily z reprezentacją punktową
        df_daily = pd.read_parquet(weather_daily_parquet)
        self.assertEqual(len(df_daily), 2910)
        self.assertIn("spatial_representation", df_daily.columns)
        self.assertTrue((df_daily["spatial_representation"] == "point_approximation_centroid").all())
        self.assertTrue(df_daily["soil_moisture_0_7cm_m3m3"].notna().all())

        # 5. Sprawdzenie raportu jakości
        q_report = json.loads(weather_quality_path.read_text(encoding="utf-8"))
        self.assertEqual(q_report["integrity_and_missing_data"]["total_missing_days_count"], 0)
        self.assertTrue(q_report["integrity_and_missing_data"]["has_unique_area_date_keys"])
        self.assertEqual(q_report["date_range"]["history_buffer_days_before_first_report"], 31)

    def test_features_dataset_and_point_in_time_cutoff_grz10(self) -> None:
        """
        Weryfikuje zbiór cech analitycznych Point-in-Time [GRZ-10]:
        1. Skrypt odtwarza `data/processed/features.parquet` z uzgodnionym słownikiem kolumn (`FEATURE_DICTIONARY`).
        2. Każda etykieta ma identyfikator źródłowego raportu (`report_id` / `observation_id`);
           łączenie nie tworzy przypadkowych kopii (`513` -> `513`, współczynnik = 1.0).
        3. Okna pogodowe 3/7/14/21 dni nie obejmują dni po przyjętym odcięciu informacji (`feature_cutoff_date < target_date`).
        4. Sprawdzono ręcznie obliczenie jednego okna 7-dniowego (`DG174806`), jeden brak danych (`DG177228` + brak dnia pogody)
           i jeden join 3-tabelowy (`DG174714`).
        5. Braki cech (`NULL`) nie są automatycznie zamieniane w zero opadu (`0.0 mm`) ani zero zbioru (`0.0 szt./h`).
        6. Zapisano liczebność i zakres danych po połączeniu w `features_quality_report.json` i `docs/features_engineering.md`.
        """
        import json
        import pandas as pd
        from src.features import (
            FEATURE_DICTIONARY,
            compute_point_in_time_weather_features,
            index_weather_by_region_and_date,
        )

        features_parquet = PROCESSED_DIR / "features.parquet"
        features_csv = PROCESSED_DIR / "features.csv"
        quality_path = PROCESSED_DIR / "features_quality_report.json"
        doc_path = ROOT_DIR / "docs" / "features_engineering.md"
        weather_daily_parquet = PROCESSED_DIR / "weather_daily.parquet"

        self.assertTrue(features_parquet.exists(), "Brak data/processed/features.parquet")
        self.assertTrue(features_csv.exists(), "Brak data/processed/features.csv")
        self.assertTrue(quality_path.exists(), "Brak data/processed/features_quality_report.json")
        self.assertTrue(doc_path.exists(), "Brak docs/features_engineering.md")

        df_feat = pd.read_parquet(features_parquet)
        df_csv = pd.read_csv(features_csv)

        # 1. Uzgodniony słownik kolumn
        expected_cols = list(FEATURE_DICTIONARY.keys())
        self.assertEqual(list(df_feat.columns), expected_cols)
        self.assertEqual(list(df_csv.columns), expected_cols)
        self.assertEqual(len(expected_cols), 70)

        # 2. Identyfikator źródłowego raportu i brak multiplikacji (1:1 = 513 rekordów)
        self.assertEqual(len(df_feat), 513)
        self.assertEqual(len(df_csv), 513)
        self.assertEqual(df_feat["report_id"].nunique(), 513)
        self.assertEqual(df_feat["observation_id"].nunique(), 513)
        self.assertTrue((df_feat["report_id"] == df_feat["observation_id"]).all())
        self.assertTrue(df_feat["report_id"].str.startswith("DG").all())
        self.assertFalse(df_feat["is_demo"].any())

        # 3. Odcięcie informacji Point-in-Time (brak wycieku z dnia prognozy t)
        self.assertTrue((df_feat["observation_date"] == df_feat["harvest_date"]).all())
        self.assertTrue((df_feat["target_date"] == df_feat["harvest_date"]).all())
        self.assertTrue((df_feat["issued_at"] == df_feat["feature_cutoff_date"]).all())
        self.assertTrue((df_feat["feature_cutoff_date"] < df_feat["target_date"]).all())
        self.assertTrue((df_feat["window_end_date"] == df_feat["feature_cutoff_date"]).all())
        self.assertTrue((df_feat["window_7d_start_date"] < df_feat["window_end_date"]).all())
        self.assertTrue((df_feat["window_14d_start_date"] < df_feat["window_7d_start_date"]).all())
        self.assertTrue((df_feat["window_21d_start_date"] < df_feat["window_14d_start_date"]).all())
        self.assertTrue((df_feat["horizon_days"] == 1).all())

        # 4a. Ręczna weryfikacja okna 7-dniowego dla DG174806 (pow. bolesławiecki 0201, target=2025-10-05, cutoff=2025-10-04)
        row_174806 = df_feat[df_feat["report_id"] == "DG174806"].iloc[0]
        self.assertEqual(row_174806["region_id"], "0201")
        self.assertEqual(row_174806["target_date"], "2025-10-05")
        self.assertEqual(row_174806["feature_cutoff_date"], "2025-10-04")
        self.assertEqual(row_174806["window_7d_start_date"], "2025-09-28")
        self.assertEqual(row_174806["window_end_date"], "2025-10-04")
        self.assertAlmostEqual(float(row_174806["precip_lag_7d_mm"]), 13.0, places=2)
        self.assertAlmostEqual(float(row_174806["temp_mean_7d_c"]), 8.3, places=1)
        self.assertEqual(int(row_174806["rainy_days_lag_7d_count"]), 3)

        # 4b & 5. Ręczna weryfikacja braków danych (NULL != 0.0)
        row_177228 = df_feat[df_feat["report_id"] == "DG177228"].iloc[0]
        self.assertEqual(row_177228["region_id"], "0218")
        self.assertFalse(bool(row_177228["has_bdl_stand_data"]))
        self.assertTrue(pd.isna(row_177228["pine_share_pct"]))
        self.assertTrue(pd.isna(row_177228["oak_beech_share_pct"]))
        self.assertTrue(pd.isna(row_177228["spruce_share_pct"]))
        self.assertTrue(pd.isna(row_177228["mean_stand_age_years"]))
        self.assertTrue(pd.isna(row_177228["dominant_moisture_type"]))
        self.assertTrue(pd.isna(row_177228["harvest_duration_h"]))
        self.assertTrue(pd.isna(row_177228["total_pieces"]))
        self.assertAlmostEqual(float(row_177228["yield_pcs_per_h"]), 10.0, places=2)

        # Wszystkie 80 rekordów z 11 powiatów bez profilu taksacyjnego BDL ma zachowany NULL (a nie 0.0)
        no_bdl_rows = df_feat[df_feat["pine_share_pct"].isna()]
        self.assertEqual(len(no_bdl_rows), 80)
        self.assertTrue(no_bdl_rows["oak_beech_share_pct"].isna().all())
        self.assertTrue(no_bdl_rows["spruce_share_pct"].isna().all())
        self.assertTrue(no_bdl_rows["mean_stand_age_years"].isna().all())
        self.assertTrue(no_bdl_rows["dominant_moisture_type"].isna().all())

        # Raport zerowego zbioru DG174777 zachowuje yield_pcs_per_h == 0.0 oraz dominant_species == NULL
        row_174777 = df_feat[df_feat["report_id"] == "DG174777"].iloc[0]
        self.assertEqual(float(row_174777["yield_pcs_per_h"]), 0.0)
        self.assertEqual(row_174777["abundance_class"], "BRAK")
        self.assertTrue(pd.isna(row_174777["dominant_species"]))

        # Symulacja braku pojedynczego dnia w szeregu pogodowym -> okno zwraca None, a nie 0.0 mm
        df_weather_daily = pd.read_parquet(weather_daily_parquet)
        weather_lookup = index_weather_by_region_and_date(df_weather_daily)
        del weather_lookup[("0201", "2025-10-02")]
        missing_window_res = compute_point_in_time_weather_features("0201", "2025-10-05", weather_lookup)
        self.assertIsNone(missing_window_res["precip_lag_7d_mm"])
        self.assertIsNone(missing_window_res["precip_lag_14d_mm"])
        self.assertIsNone(missing_window_res["precip_lag_21d_mm"])
        self.assertAlmostEqual(float(missing_window_res["precip_cutoff_1d_mm"]), 7.9, places=2)

        # 4c. Ręczna weryfikacja łączenia 3-tabelowego (DG174714, pow. kłodzki 0208, 2025-10-05)
        row_174714 = df_feat[df_feat["report_id"] == "DG174714"].iloc[0]
        self.assertEqual(row_174714["region_id"], "0208")
        self.assertEqual(row_174714["dominant_species"], "podgrzybek_brunatny")
        self.assertAlmostEqual(float(row_174714["forest_cover_pct"]), 48.9, places=2)
        self.assertAlmostEqual(float(row_174714["spruce_share_pct"]), 58.0, places=2)
        self.assertEqual(row_174714["dominant_moisture_type"], "wilgotne")
        self.assertAlmostEqual(float(row_174714["precip_lag_7d_mm"]), 9.8, places=2)
        self.assertAlmostEqual(float(row_174714["precip_lag_14d_mm"]), 24.8, places=2)
        self.assertAlmostEqual(float(row_174714["precip_lag_21d_mm"]), 33.5, places=2)
        self.assertAlmostEqual(float(row_174714["temp_min_night_c"]), -2.1, places=2)
        self.assertAlmostEqual(float(row_174714["soil_moisture_0_7cm_m3m3"]), 0.3248, places=4)

        # 6. Sprawdzenie raportu jakości i liczebności po połączeniu
        q_report = json.loads(quality_path.read_text(encoding="utf-8"))
        self.assertEqual(q_report["dataset_summary"]["valid_training_observations_count"], 513)
        self.assertEqual(q_report["dataset_summary"]["multiplication_factor"], 1.0)
        self.assertTrue(q_report["dataset_summary"]["has_1_to_1_label_integrity"])
        self.assertTrue(q_report["temporal_ranges_and_cutoff_rules"]["no_weather_after_cutoff_verified"])
        self.assertEqual(q_report["splits_distribution"]["split_2way"]["train"], 386)
        self.assertEqual(q_report["splits_distribution"]["split_2way"]["test"], 127)

    def test_evaluation_protocol_and_baseline_grz13(self) -> None:
        """
        Weryfikuje protokół ewaluacji i modele odniesienia [GRZ-13]:
        - obecność i spójność `split_metadata.json`, `baseline_metrics.json` oraz `docs/evaluation_protocol.md`,
        - deterministyczny podział czasowy (386 Train / 127 Test = 513 łącznie),
        - brak wycieku danych (0 wspólnych ID, max_train_date < min_test_date),
        - dopasowanie predyktorów wyłącznie na zbiorze treningowym,
        - metryki regresji (MAE, RMSE) i klasyfikacji (Macro-F1, Macierz pomyłek),
        - poprawność klasyfikatora obfitości zbioru (`classify_abundance`).
        """
        import json
        import numpy as np
        import pandas as pd
        from src.evaluation import classify_abundance
        from src.baseline import GlobalMeanRegressor, MajorityClassClassifier

        split_meta_path = PROCESSED_DIR / "split_metadata.json"
        metrics_path = PROCESSED_DIR / "baseline_metrics.json"
        doc_path = ROOT_DIR / "docs" / "evaluation_protocol.md"

        self.assertTrue(split_meta_path.exists(), "Brak data/processed/split_metadata.json")
        self.assertTrue(metrics_path.exists(), "Brak data/processed/baseline_metrics.json")
        self.assertTrue(doc_path.exists(), "Brak docs/evaluation_protocol.md")

        # 1. Weryfikacja metadanych podziału (split_metadata.json)
        split_meta = json.loads(split_meta_path.read_text(encoding="utf-8"))
        self.assertEqual(split_meta["total_valid_records"], 513)

        p_train = split_meta["primary_split_train_test"]["train"]
        p_test = split_meta["primary_split_train_test"]["test"]
        self.assertEqual(p_train["count"], 386)
        self.assertEqual(p_test["count"], 127)
        self.assertEqual(p_train["count"] + p_test["count"], 513)

        # Sprawdzenie braku wycieków
        self.assertEqual(split_meta["anti_leakage_checks"]["report_id_overlap_train_test"], 0)
        self.assertTrue(split_meta["anti_leakage_checks"]["temporal_gap_maintained"])
        self.assertTrue(p_train["date_max"] < p_test["date_min"])

        train_ids = set(p_train["report_ids"])
        test_ids = set(p_test["report_ids"])
        self.assertEqual(len(train_ids.intersection(test_ids)), 0)

        # 2. Weryfikacja metryk bazowych (baseline_metrics.json)
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        self.assertIn("regression_benchmarks", metrics)
        self.assertIn("classification_benchmarks", metrics)
        self.assertIn("target_evaluation_criteria_for_ml_models", metrics)

        # Regresja: MAE i RMSE
        reg_mean = metrics["regression_benchmarks"]["global_mean"]["test_metrics"]
        self.assertGreater(reg_mean["mae_pcs_per_h"], 10.0)
        self.assertGreater(reg_mean["rmse_pcs_per_h"], 15.0)
        self.assertFalse(reg_mean["r2_interpretable"])

        # Klasyfikacja: Macro-F1 i Confusion Matrix
        cls_maj = metrics["classification_benchmarks"]["majority_class"]["test_metrics"]
        self.assertGreater(cls_maj["macro_f1"], 0.15)
        self.assertEqual(len(cls_maj["confusion_matrix"]), 3)
        self.assertEqual(len(cls_maj["confusion_matrix"][0]), 3)

        # 3. Test jednostkowy funkcji pomocniczych
        self.assertEqual(classify_abundance(2.5), "BRAK")
        self.assertEqual(classify_abundance(5.0), "SREDNIO")
        self.assertEqual(classify_abundance(20.0), "SREDNIO")
        self.assertEqual(classify_abundance(20.5), "WYSYP")

        # Test predyktorów bazowych
        g_reg = GlobalMeanRegressor().fit(None, pd.Series([10.0, 20.0, 30.0]))
        preds = g_reg.predict(3)
        np.testing.assert_array_almost_equal(preds, [20.0, 20.0, 20.0])

        m_cls = MajorityClassClassifier().fit(None, pd.Series(["BRAK", "SREDNIO", "SREDNIO"]))
        cls_preds = m_cls.predict(2)
        self.assertEqual(list(cls_preds), ["SREDNIO", "SREDNIO"])

    def test_eda_and_lag_analysis_grz11(self) -> None:
        """
        Weryfikuje eksploracyjną analizę danych i badanie opóźnienia opad -> zbiory [GRZ-11]:
        1. Co najmniej 3 czytelne wykresy PNG z jednostkami, okresem i liczebnością próby (w katalogu docs/figures/).
        2. Sprawdzenie wrażliwości wyniku na dominację pojedynczego regionu (0201, Top-3, Top-5) oraz sezonu (3 fazy jesieni).
        3. Porównanie dostępnych okien opadów (1d, 7d, 14d, 21d, przedziały tygodniowe, krzywa k=1..21d) z odnotowaniem także słabych zależności.
        4. Oddzielenie obfitości raportów (wolumen dzienny, 2.61x wyższy w weekendy) od obfitości grzybów (yield_pcs_per_h, mediana 15.0 vs 15.0 szt./h) oraz jawne zastrzeżenie korelacja != przyczynowość.
        5. Zapisane rekomendacje do modelu (REC-01..REC-05) oraz ograniczenia filtrowania gatunków (55.17% mieszane/NULL).
        """
        import json

        eda_json_path = PROCESSED_DIR / "eda_summary.json"
        eda_doc_path = ROOT_DIR / "docs" / "eda_and_lag_analysis.md"
        notebook_path = ROOT_DIR / "notebooks" / "01_eda_lag_effect.ipynb"
        figures_dir = ROOT_DIR / "docs" / "figures"

        self.assertTrue(eda_json_path.exists(), "Brak data/processed/eda_summary.json")
        self.assertTrue(eda_doc_path.exists(), "Brak docs/eda_and_lag_analysis.md")
        self.assertTrue(notebook_path.exists(), "Brak notebooks/01_eda_lag_effect.ipynb")

        # 1. Weryfikacja co najmniej 3 wykresów PNG (wygenerowano 5)
        expected_figs = [
            "eda_01_yield_and_reports_distribution.png",
            "eda_02_seasonality_and_volume_vs_yield.png",
            "eda_03_precipitation_lag_comparison.png",
            "eda_04_regional_and_seasonal_sensitivity.png",
            "eda_05_missingness_and_species_constraints.png",
        ]
        self.assertGreaterEqual(len(expected_figs), 3)
        for fname in expected_figs:
            fpath = figures_dir / fname
            self.assertTrue(fpath.exists(), f"Brak wykresu {fpath}")
            self.assertGreater(fpath.stat().st_size, 25_000, f"Wykres {fname} jest zbyt mały/pusty")

        summary = json.loads(eda_json_path.read_text(encoding="utf-8"))

        # 2. Sprawdzenie wrażliwości na dominację regionu i sezonu
        self.assertEqual(summary["yield_and_reports_distribution"]["n_valid_observations"], 513)
        self.assertEqual(summary["regional_concentration"]["top_1_region_id"], "0201")
        self.assertAlmostEqual(summary["regional_concentration"]["top_1_region_share_pct"], 19.69, places=2)

        reg_sens = summary["regional_dominance_sensitivity"]
        self.assertEqual(len(reg_sens), 4)
        for s in reg_sens:
            self.assertGreater(s["corr_rainy_days_14d"]["pearson_r"], 0.20)
            self.assertGreater(s["corr_precip_slice_15_21d"]["spearman_rho"], 0.14)

        seas_sens = summary["seasonal_dominance_sensitivity"]
        self.assertEqual(len(seas_sens), 3)
        self.assertEqual(sum(s["n"] for s in seas_sens), 513)

        # 3. Porównanie okien opadów i krzywej k=1..21 dni
        corr_map = {c["feature"]: c for c in summary["weather_and_habitat_correlations"]}
        self.assertIn("precip_cutoff_1d_mm", corr_map)
        self.assertIn("precip_lag_7d_mm", corr_map)
        self.assertIn("precip_lag_14d_mm", corr_map)
        self.assertIn("precip_lag_21d_mm", corr_map)
        self.assertIn("precip_slice_15_21d_mm", corr_map)
        self.assertIn("rainy_days_lag_14d_count", corr_map)

        self.assertLess(corr_map["precip_lag_7d_mm"]["pearson_r"], 0.0)
        self.assertGreater(corr_map["precip_lag_21d_mm"]["pearson_r"], 0.0)
        self.assertGreater(corr_map["precip_slice_15_21d_mm"]["spearman_rho"], 0.15)
        self.assertGreater(corr_map["rainy_days_lag_14d_count"]["pearson_r"], 0.25)

        lag_curve = summary["rolling_lag_curve_1_to_21_days"]
        self.assertEqual(len(lag_curve), 21)

        # 4. Oddzielenie obfitości raportów od obfitości grzybów oraz korelacja != przyczynowość
        va = summary["report_volume_vs_mushroom_abundance"]
        self.assertGreater(va["weekend_to_weekday_volume_ratio"], 2.5)
        self.assertLess(va["report_volume_mannwhitney_p"], 0.001)
        self.assertEqual(
            va["mushroom_yield_weekday_median_pcs_per_h"],
            va["mushroom_yield_weekend_median_pcs_per_h"],
        )
        self.assertGreater(va["mushroom_yield_mannwhitney_p"], 0.5)

        doc_text = eda_doc_path.read_text(encoding="utf-8")
        self.assertIn("przyczynowo", doc_text.lower())
        self.assertIn("Obfitość raportów", doc_text)
        self.assertIn("Obfitość grzybów", doc_text)

        # 5. Rekomendacje do modelu i ograniczenia filtrowania gatunków
        sp = summary["species_filtering_constraints"]
        self.assertEqual(sp["mixed_or_null_species_count"], 283)
        self.assertGreater(sp["mixed_or_null_species_pct"], 55.0)
        self.assertGreaterEqual(len(summary["modeling_recommendations"]), 5)

        nb_data = json.loads(notebook_path.read_text(encoding="utf-8"))
        self.assertEqual(nb_data["nbformat"], 4)
        self.assertGreaterEqual(len(nb_data["cells"]), 6)

    def test_real_reports_and_coverage_in_streamlit_grz12(self) -> None:
        """
        Weryfikuje wszystkie 5 warunków ukończenia zadania [GRZ-12]:
        1. Mapa wczytuje rzeczywiste dane z `data/processed/` (`is_demo = False`, `N = 513` raportów, 30 powiatów),
           a nie tylko próbkę demonstracyjną (`data/demo/`).
        2. Widoczne są okres (`2025-09-01` .. `2025-11-02`), legenda i jednostka przestrzenna (`powiat`, TERYT 4-znaki).
        3. Filtry (zakres dat / pojedyncza data, gatunek obserwacji, powiat, promień) zmieniają mapę
           oraz liczebność dostępnych raportów.
        4. Brak raportów w powiecie (`reports_count == 0`) jest pokazany jako brak danych (`BRAK_DANYCH` / `NULL`),
           a nigdy jako `0.0 szt./h`.
        5. Można obejrzeć próbkę rekordów i sprawdzić zgodność 1:1 z tabelą źródłową (`reports.parquet`,
           `reports_spatial.parquet`, `forest_features.parquet`, `features.parquet`).
        """
        real_bundle = load_real_observations_bundle()

        # 1. Rzeczywiste dane, a nie próbka demonstracyjna
        self.assertEqual(len(real_bundle.areas_by_id), 30)
        self.assertFalse(any(p.get("is_demo", True) for p in real_bundle.areas_by_id.values()))
        self.assertEqual(len(real_bundle.reports_df), 518)
        self.assertEqual(len(real_bundle.features_df), 513)
        self.assertEqual(real_bundle.min_date, "2025-09-01")
        self.assertEqual(real_bundle.max_date, "2025-11-02")

        # 2 & 4. Pełny sezon: 28 powiatów z danymi, 2 powiaty (0217, 0262) jako BRAK_DANYCH (mean_yield = None, NIE 0.0)
        res_all = filter_real_observations_and_aggregate_by_county(
            real_bundle=real_bundle,
            date_from="2025-09-01",
            date_to="2025-11-02",
            species_filter="all",
        )
        self.assertEqual(res_all["filtered_reports_count"], 513)
        self.assertEqual(res_all["covered_counties_count"], 28)
        self.assertEqual(res_all["no_data_counties_count"], 2)
        self.assertEqual(sorted(res_all["no_data_counties_ids"]), ["0217", "0262"])

        for no_data_id in ("0217", "0262"):
            rec_empty = res_all["county_by_id"][no_data_id]
            self.assertEqual(rec_empty["reports_count"], 0)
            self.assertFalse(rec_empty["has_reports"])
            self.assertEqual(rec_empty["status_code"], "BRAK_DANYCH")
            self.assertIsNone(rec_empty["mean_yield_pcs_per_h"])

        # Sprawdzenie wzbogacenia GeoJSON na potrzeby mapy w obu trybach kolorowania
        geo_yield = enrich_geojson_with_real_observations(
            real_bundle.areas_geojson, res_all["county_by_id"], color_mode="observed_yield"
        )
        geo_cov = enrich_geojson_with_real_observations(
            real_bundle.areas_geojson, res_all["county_by_id"], color_mode="report_coverage"
        )
        self.assertEqual(len(geo_yield["features"]), 30)
        self.assertEqual(len(geo_cov["features"]), 30)

        props_0217 = [
            f["properties"] for f in geo_yield["features"] if f["properties"]["area_id"] == "0217"
        ][0]
        self.assertEqual(props_0217["status_code"], "BRAK_DANYCH")
        self.assertIn("BRAK DANYCH", props_0217["observed_yield_label"])
        self.assertEqual(props_0217["fill_color"], [180, 180, 180, 150])

        props_0201_cov = [
            f["properties"] for f in geo_cov["features"] if f["properties"]["area_id"] == "0201"
        ][0]
        self.assertEqual(props_0201_cov["reports_count"], 101)
        self.assertEqual(props_0201_cov["fill_color"], [29, 78, 137, 215])

        # Punkty precyzyjnych zgłoszeń nie obejmują raportów county_aggregate (479 z 513; 34 to county_aggregate)
        pts_all = build_precise_report_points_layer_data(res_all["filtered_reports_df"])
        self.assertEqual(len(pts_all), 479)

        # 3. Zmiana filtrów (okres dat, gatunek obserwacji, pojedynczy powiat) zmienia mapę i liczebność raportów
        res_podgrzybek = filter_real_observations_and_aggregate_by_county(
            real_bundle=real_bundle,
            date_from="2025-09-01",
            date_to="2025-11-02",
            species_filter="podgrzybek_brunatny",
        )
        self.assertEqual(res_podgrzybek["filtered_reports_count"], 114)
        self.assertLess(res_podgrzybek["covered_counties_count"], 28)
        self.assertGreater(res_podgrzybek["no_data_counties_count"], 2)

        res_borowik = filter_real_observations_and_aggregate_by_county(
            real_bundle=real_bundle,
            date_from="2025-09-01",
            date_to="2025-11-02",
            species_filter="borowik_szlachetny",
        )
        self.assertEqual(res_borowik["filtered_reports_count"], 78)

        res_single_day = filter_real_observations_and_aggregate_by_county(
            real_bundle=real_bundle,
            date_from="2025-10-05",
            date_to="2025-10-05",
            species_filter="all",
        )
        self.assertGreater(res_single_day["filtered_reports_count"], 0)
        self.assertLess(res_single_day["filtered_reports_count"], 50)
        self.assertGreater(res_single_day["no_data_counties_count"], 15)

        res_county_0208 = filter_real_observations_and_aggregate_by_county(
            real_bundle=real_bundle,
            date_from="2025-09-01",
            date_to="2025-11-02",
            species_filter="all",
            region_filter="0208",
        )
        self.assertEqual(res_county_0208["in_radius_counties_count"], 1)
        self.assertEqual(res_county_0208["covered_counties_ids"], ["0208"])
        self.assertEqual(res_county_0208["filtered_reports_count"], 24)

        # 5. Weryfikacja zgodności próbki rekordów z tabelami źródłowymi (1:1)
        for sample_rid in ("DG174806", "DG174714", "DG177228", "DG174777"):
            ver = verify_record_against_source_tables(sample_rid, real_bundle)
            self.assertTrue(
                ver["all_fields_match"],
                f"Rekord {sample_rid} ma niezgodność ze źródłem: {ver['comparison_rows']}",
            )
            self.assertEqual(len(ver["comparison_rows"]), 13)
            self.assertTrue(ver["source_url"].startswith("https://www.grzyby.pl/"))

        # Sprawdzenie słownika etykiet filtra gatunku obserwacji
        self.assertIn("mieszane", OBSERVATION_SPECIES_FILTER_LABELS)
        self.assertIn("__NULL__", OBSERVATION_SPECIES_FILTER_LABELS)

    def test_first_model_and_complete_pipeline_grz14(self) -> None:
        """
        Weryfikuje wszystkie 5 warunków ukończenia zadania [GRZ-14]:
        1. Trening uruchamia się z udokumentowanego polecenia (`python scripts/train_model.py`).
        2. Model porównano z baseline (oraz wariantami Gradient Boosting) na tym samym podziale czasowym
           (`primary_split_train_test`: 386 Train / 127 Test).
        3. Zapisany artefakt (`.joblib`) obejmuje potrzebne kodowanie kategorii i obsługę braków (`NULL != 0.0`).
        4. Metadane (`models/model_metadata.json`, `models/feature_list.json`) podają wersję danych, daty treningu,
           cechy, cel oraz jednostkę wyniku (`szt./h`).
        5. Przykład predykcji (`python scripts/predict_example.py` / `predict_with_saved_pipelines`) daje się
           wykonać bez uruchamiania całego treningu na danych z `models/example_input.json`.
        """
        import json
        import joblib
        import pandas as pd
        from src.config import MODELS_DIR
        from src.model_pipeline import (
            DomainFeatureProcessor,
            FORBIDDEN_LEAKAGE_COLS,
            RAW_INPUT_FEATURES,
            predict_with_saved_pipelines,
        )

        reg_joblib = MODELS_DIR / "rf_yield_pipeline.joblib"
        clf_joblib = MODELS_DIR / "rf_abundance_pipeline.joblib"
        meta_path = MODELS_DIR / "model_metadata.json"
        feat_list_path = MODELS_DIR / "feature_list.json"
        ex_in_json = MODELS_DIR / "example_input.json"
        ex_in_csv = MODELS_DIR / "example_input.csv"
        ex_out_json = MODELS_DIR / "example_output.json"
        ex_out_csv = MODELS_DIR / "example_output.csv"
        eval_json = PROCESSED_DIR / "model_evaluation.json"
        doc_path = ROOT_DIR / "docs" / "model_training.md"
        train_script = ROOT_DIR / "scripts" / "train_model.py"
        pred_script = ROOT_DIR / "scripts" / "predict_example.py"

        for p in (
            reg_joblib,
            clf_joblib,
            meta_path,
            feat_list_path,
            ex_in_json,
            ex_in_csv,
            ex_out_json,
            ex_out_csv,
            eval_json,
            doc_path,
            train_script,
            pred_script,
        ):
            self.assertTrue(p.exists(), f"Brak wymaganego pliku [GRZ-14]: {p}")

        # 1 & 4. Weryfikacja metadanych: wersja danych, daty treningu, cechy, cel, jednostka wyniku
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.assertEqual(meta["training_command"], "python scripts/train_model.py")
        self.assertEqual(meta["prediction_example_command"], "python scripts/predict_example.py")

        data_ver = meta["data_version"]
        self.assertEqual(data_ver["source_file"], "data/processed/features.parquet")
        self.assertEqual(len(data_ver["source_sha256"]), 64)
        self.assertEqual(data_ver["total_valid_observations"], 513)
        self.assertEqual(data_ver["train_observations"], 386)
        self.assertEqual(data_ver["test_observations"], 127)
        self.assertFalse(data_ver["is_demo_records_present"])

        t_dates = meta["training_dates"]
        self.assertEqual(t_dates["split_cutoff_date"], "2025-10-12")
        self.assertEqual(t_dates["train_date_min"], "2025-09-01")
        self.assertEqual(t_dates["train_date_max"], "2025-10-12")
        self.assertEqual(t_dates["test_date_min"], "2025-10-13")
        self.assertEqual(t_dates["test_date_max"], "2025-11-02")
        self.assertEqual(t_dates["anti_leakage_verified"]["report_id_overlap_train_test"], 0)
        self.assertTrue(t_dates["anti_leakage_verified"]["temporal_gap_strictly_positive"])
        self.assertTrue(t_dates["anti_leakage_verified"]["matches_grz13_split_metadata_1_to_1"])

        target_info = meta["target"]
        self.assertEqual(target_info["primary_regression_target"], "yield_pcs_per_h")
        self.assertEqual(target_info["predicted_output_column"], "predicted_yield_pcs_per_h")
        self.assertEqual(target_info["target_unit"], "szt./h")
        self.assertEqual(target_info["secondary_classification_target"], "abundance_class")

        feat_list = json.loads(feat_list_path.read_text(encoding="utf-8"))
        self.assertEqual(feat_list["raw_input_features"], RAW_INPUT_FEATURES)
        self.assertEqual(len(FORBIDDEN_LEAKAGE_COLS.intersection(set(RAW_INPUT_FEATURES))), 0)
        self.assertGreaterEqual(len(feat_list["regression_top_15_feature_importances"]), 10)

        # 2. Weryfikacja porównania z baseline na tym samym podziale
        comp = meta["evaluation_and_baseline_comparison"]
        reg_comp = comp["regression_comparison_on_test"]
        cls_comp = comp["classification_comparison_on_test"]

        rf_reg_test = reg_comp["random_forest_regressor_primary"]["test_metrics"]
        base_mean_test = reg_comp["baseline_global_mean"]["test_metrics"]
        base_pow_test = reg_comp["baseline_powiat_historical_mean"]["test_metrics"]

        self.assertEqual(rf_reg_test["sample_count"], 127)
        self.assertEqual(base_mean_test["sample_count"], 127)
        self.assertLess(rf_reg_test["mae_pcs_per_h"], base_mean_test["mae_pcs_per_h"])
        self.assertLess(rf_reg_test["mae_pcs_per_h"], base_pow_test["mae_pcs_per_h"])
        self.assertLess(rf_reg_test["rmse_pcs_per_h"], base_pow_test["rmse_pcs_per_h"])
        self.assertGreater(rf_reg_test["spearman_rho"], base_pow_test["spearman_rho"])
        self.assertGreater(rf_reg_test["spearman_rho"], 0.30)

        rf_cls_test = cls_comp["random_forest_classifier_primary"]["test_metrics"]
        base_maj_test = cls_comp["baseline_majority_class"]["test_metrics"]
        base_pow_maj_test = cls_comp["baseline_powiat_historical_majority"]["test_metrics"]

        self.assertGreater(rf_cls_test["macro_f1"], base_maj_test["macro_f1"])
        self.assertGreater(rf_cls_test["macro_f1"], base_pow_maj_test["macro_f1"])
        self.assertGreaterEqual(rf_cls_test["macro_f1"], 0.42)

        # 3 & 5. Weryfikacja artefaktów .joblib, kodowania kategorii, obsługi braków i predykcji bez treningu
        reg_pipe = joblib.load(reg_joblib)
        clf_pipe = joblib.load(clf_joblib)
        self.assertIn("domain_fe", reg_pipe.named_steps)
        self.assertIn("preprocessor", reg_pipe.named_steps)
        self.assertIn("model", reg_pipe.named_steps)

        # Sprawdzenie obecności missingindicator_ dla braków BDL w ColumnTransformer
        encoded_names = list(reg_pipe.named_steps["preprocessor"].get_feature_names_out())
        self.assertTrue(any("missingindicator_" in name for name in encoded_names))
        self.assertTrue(any("dominant_moisture_type_" in name for name in encoded_names))

        # Blokada bezpieczeństwa przed treningiem/predykcją na danych demonstracyjnych (is_demo=True)
        with self.assertRaises(ValueError):
            DomainFeatureProcessor().transform([{"area_id": "0201", "is_demo": True}])

        # Wykonanie predykcji z zapisanego potoku bez uruchamiania treningu
        ex_inputs = json.loads(ex_in_json.read_text(encoding="utf-8"))
        self.assertEqual(len(ex_inputs), 5)
        # Rekord #3 (0218) ma braki BDL = None, a rekord #4 (0217) to powiat nieobecny w treningu
        self.assertIsNone(ex_inputs[2]["pine_share_pct"])
        self.assertEqual(ex_inputs[3]["area_id"], "0217")

        live_preds = predict_with_saved_pipelines(ex_inputs)
        saved_preds = json.loads(ex_out_json.read_text(encoding="utf-8"))
        self.assertEqual(len(live_preds), 5)
        self.assertEqual(len(saved_preds), 5)
        for live, saved in zip(live_preds, saved_preds):
            self.assertEqual(live.keys(), saved.keys())
            for k in saved:
                if k == "predicted_yield_pcs_per_h":
                    self.assertAlmostEqual(float(live[k]), float(saved[k]), places=2)
                elif k == "class_probabilities":
                    self.assertEqual(live[k].keys(), saved[k].keys())
                    for cls_name in saved[k]:
                        self.assertAlmostEqual(float(live[k][cls_name]), float(saved[k][cls_name]), places=2)
                else:
                    self.assertEqual(live[k], saved[k])

        for pred in live_preds:
            self.assertGreaterEqual(pred["predicted_yield_pcs_per_h"], 0.0)
            self.assertEqual(pred["target_unit"], "szt./h")
            self.assertIn(pred["abundance_class"], ("BRAK", "SREDNIO", "WYSYP"))
            self.assertIn(pred["abundance_class_classifier"], ("BRAK", "SREDNIO", "WYSYP"))
            self.assertFalse(pred["is_demo"])

    def test_prediction_input_builder_grz15(self) -> None:
        """
        Weryfikuje budowanie wejścia do prognoz [GRZ-15]:
        1. Nazwy, jednostki i typy cech zgadzają się z tabelą treningową (`features.parquet`).
        2. Rekordy zawierają jawne `issued_at` i `target_date` dla horyzontów 1–3 dni.
        3. Przyszła rzeczywista pogoda (`date > issued_at`) nie jest używana w historycznej symulacji.
        4. Niepełna historia zwraca `NULL` zamiast `0.0` i oznacza `PARTIAL_HISTORY`.
        5. Obszar spoza pokrycia (`9999`) jest poprawnie blokowany lub oznaczany jako `OUT_OF_COVERAGE`.
        """
        import json
        import pandas as pd
        from src.features import FEATURE_DICTIONARY
        from src.inference_features import (
            MODEL_INPUT_FEATURE_COLUMNS,
            RegionOutOfCoverageError,
            build_prediction_input_row,
            build_prediction_inputs_batch,
            load_inference_reference_data,
        )

        sample_parquet = PROCESSED_DIR / "prediction_inputs_sample.parquet"
        report_json = PROCESSED_DIR / "prediction_inputs_quality_report.json"
        doc_path = ROOT_DIR / "docs" / "prediction_input_contract.md"

        self.assertTrue(sample_parquet.exists(), "Brak prediction_inputs_sample.parquet")
        self.assertTrue(report_json.exists(), "Brak prediction_inputs_quality_report.json")
        self.assertTrue(doc_path.exists(), "Brak docs/prediction_input_contract.md")

        df_train = pd.read_parquet(PROCESSED_DIR / "features.parquet")
        df_sample = pd.read_parquet(sample_parquet)

        # 1. Nazwy i typy cech zgodne z pipeline'em treningowym
        self.assertEqual(len(df_sample), 90)  # 30 powiatów * 3 horyzonty
        for col in MODEL_INPUT_FEATURE_COLUMNS:
            self.assertIn(col, df_sample.columns)
            self.assertIn(col, df_train.columns)
            self.assertIn(col, FEATURE_DICTIONARY)
            if FEATURE_DICTIONARY[col]["type"] in ("float64", "float64 (nullable)"):
                self.assertEqual(str(df_sample[col].dtype), "float64")

        # 2. Sprawdzenie dat wystawienia i docelowych dla horyzontów 1, 2, 3
        self.assertTrue((df_sample["issued_at"] == "2025-10-18").all())
        self.assertTrue((df_sample["feature_cutoff_date"] == "2025-10-18").all())
        self.assertEqual(
            sorted(df_sample["target_date"].unique().tolist()),
            ["2025-10-19", "2025-10-20", "2025-10-21"],
        )

        # 3. Brak wycieku przyszłej rzeczywistej pogody
        forest_lookup, weather_lookup = load_inference_reference_data()
        truncated_weather = {k: v for k, v in weather_lookup.items() if k[1] <= "2025-10-18"}

        df_full = build_prediction_inputs_batch(
            issued_at="2025-10-18",
            horizons=(1, 2, 3),
            region_ids=("0201", "0208", "0218"),
            forest_lookup=forest_lookup,
            weather_lookup=weather_lookup,
        )
        df_trunc = build_prediction_inputs_batch(
            issued_at="2025-10-18",
            horizons=(1, 2, 3),
            region_ids=("0201", "0208", "0218"),
            forest_lookup=forest_lookup,
            weather_lookup=truncated_weather,
        )
        pd.testing.assert_frame_equal(
            df_full[MODEL_INPUT_FEATURE_COLUMNS],
            df_trunc[MODEL_INPUT_FEATURE_COLUMNS],
        )

        # 4. Niepełna historia (2025-08-10: archiwum od 2025-08-01 -> okno 14d i 21d muszą być NULL)
        row_partial = build_prediction_input_row(
            region_id="0201",
            issued_at="2025-08-10",
            horizon_days=2,
            forest_lookup=forest_lookup,
            weather_lookup=weather_lookup,
        )
        self.assertEqual(row_partial["history_completeness"], "PARTIAL_HISTORY")
        self.assertEqual(row_partial["missing_weather_days_21d"], 11)
        self.assertIsNotNone(row_partial["precip_lag_7d_mm"])
        self.assertIsNone(row_partial["precip_lag_14d_mm"])
        self.assertIsNone(row_partial["precip_lag_21d_mm"])

        # 5. Obszar spoza pokrycia
        with self.assertRaises(RegionOutOfCoverageError):
            build_prediction_input_row(
                region_id="9999",
                issued_at="2025-10-18",
                horizon_days=1,
                forest_lookup=forest_lookup,
                weather_lookup=weather_lookup,
            )

        row_ooc = build_prediction_input_row(
            region_id="9999",
            issued_at="2025-10-18",
            horizon_days=1,
            forest_lookup=forest_lookup,
            weather_lookup=weather_lookup,
            allow_out_of_coverage=True,
        )
        self.assertFalse(row_ooc["is_region_covered"])
        self.assertEqual(row_ooc["history_completeness"], "OUT_OF_COVERAGE")

        # Raport jakości z CLI
        rep = json.loads(report_json.read_text(encoding="utf-8"))
        self.assertEqual(rep["rows_generated"], 90)
        self.assertTrue(rep["edge_case_checks"]["future_weather_leakage_test"]["identical_features_without_future_weather"])

    def test_model_predictions_map_integration_grz16(self) -> None:
        """
        Weryfikuje wszystkie 5 warunków ukończenia zadania [GRZ-16] (Połączenie modelu z mapą prognoz):
        1. Zmiana daty lub obszaru uruchamia właściwą predykcję (na żywo z `.joblib`) albo wybiera
           przygotowany wynik z `data/processed/predictions.csv`.
        2. Mapa (GeoJSON) zawiera skalę kolorów zgodną z jednostką wyniku (`szt./h`), datę docelową,
           datę odcięcia, jednostkę i źródło.
        3. Obszary bez wystarczających danych (np. niepełna 21-dniowa historia pogodowa dla `2025-08-11`)
           są jawnie oznaczane jako `NIEDOSTEPNY` (`predicted_yield_pcs_per_h = None`).
        4. Dane demonstracyjne (`DEMO_MOCK`), wynik regułowy (`RULE_BASED_INDEX`) i wynik ML (`ML_MODEL`)
           są ściśle rozdzielone i nie są mylone.
        5. Wartości na mapie (`enriched_geojson`) są w 100% zgodne 1:1 z bezpośrednim wywołaniem
           zapisanego potoku `.joblib` dla wielu powiatów (w tym bez BDL `0218` i bez raportów `0217`).
        """
        import json
        from src.config import ABUNDANCE_CLASSES, PREDICTION_SOURCE_METADATA, YIELD_COLOR_SCALE_BINS
        from src.geo_utils import yield_pcs_per_h_to_rgba
        from src.prediction_service import (
            generate_predictions_for_date,
            load_precomputed_predictions_df,
            verify_map_predictions_against_direct_model,
        )

        preds_csv = PROCESSED_DIR / "predictions.csv"
        ver_report_path = PROCESSED_DIR / "predictions_verification_report.json"
        doc_path = ROOT_DIR / "docs" / "map_predictions_integration.md"

        self.assertTrue(preds_csv.exists(), "Brak data/processed/predictions.csv")
        self.assertTrue(ver_report_path.exists(), "Brak data/processed/predictions_verification_report.json")
        self.assertTrue(doc_path.exists(), "Brak docs/map_predictions_integration.md")

        areas_geojson, areas_by_id = load_areas_geojson(PROCESSED_DIR / "areas.geojson")
        precomputed_df = load_precomputed_predictions_df(preds_csv)
        self.assertIsNotNone(precomputed_df)
        self.assertEqual(len(precomputed_df), 4500)
        self.assertFalse(precomputed_df["is_demo"].any())

        # 1a. Data z zakresu prekomputowanego (2025-10-19, H=1) wybiera gotowy wynik z predictions.csv
        res_oct19 = generate_predictions_for_date(
            target_date="2025-10-19",
            horizon_days=1,
            species_filter="all",
            prediction_engine="ML_MODEL",
            areas_by_id=areas_by_id,
            precomputed_df=precomputed_df,
        )
        self.assertTrue(res_oct19["used_precomputed_csv"])
        self.assertEqual(res_oct19["available_count"], 30)
        self.assertEqual(res_oct19["unavailable_count"], 0)
        self.assertEqual(res_oct19["target_unit"], "szt./h")
        self.assertEqual(res_oct19["target_date"], "2025-10-19")
        self.assertEqual(res_oct19["issued_at"], "2025-10-18")
        self.assertFalse(res_oct19["is_demo"])

        # 1b. Zmiana daty (2025-10-05) i gatunku (borowik_szlachetny) uruchamia predykcję na żywo z .joblib
        res_oct05 = generate_predictions_for_date(
            target_date="2025-10-05",
            horizon_days=2,
            species_filter="borowik_szlachetny",
            prediction_engine="ML_MODEL",
            areas_by_id=areas_by_id,
            precomputed_df=precomputed_df,
            region_filter="0206",
        )
        self.assertFalse(res_oct05["used_precomputed_csv"])
        self.assertEqual(res_oct05["in_filter_count"], 1)
        self.assertEqual(res_oct05["available_count"], 1)
        self.assertNotEqual(
            res_oct19["records_by_area"]["0206"]["predicted_yield_pcs_per_h"],
            res_oct05["records_by_area"]["0206"]["predicted_yield_pcs_per_h"],
        )

        # 2. Skala kolorów zgodna z jednostką szt./h i poprawne atrybuty GeoJSON
        self.assertEqual(len(YIELD_COLOR_SCALE_BINS), 5)
        rgba_high, lbl_high = yield_pcs_per_h_to_rgba(32.5)
        self.assertIn("szt./h", lbl_high)
        self.assertEqual(rgba_high, [20, 83, 45, 220])
        rgba_none, lbl_none = yield_pcs_per_h_to_rgba(None)
        self.assertEqual(rgba_none, ABUNDANCE_CLASSES["NIEDOSTEPNY"]["rgba"])

        geo_oct19 = enrich_geojson_with_predictions(
            areas_geojson, res_oct19["records_by_area"], color_mode="yield_scale"
        )
        feat_0201 = [f for f in geo_oct19["features"] if f["properties"]["area_id"] == "0201"][0]["properties"]
        self.assertEqual(feat_0201["target_date"], "2025-10-19")
        self.assertEqual(feat_0201["prediction_source"], "ML_MODEL")
        self.assertEqual(feat_0201["prediction_source_badge"], "WYNIK ML")
        self.assertIn("szt./h", feat_0201["predicted_yield_label"])
        self.assertIn("2025-10-19", feat_0201["tooltip_sub"])

        # 3. Obszary bez wystarczających danych (niepełna 21d historia dla 2025-08-11) są NIEDOSTĘPNE
        res_unavail = generate_predictions_for_date(
            target_date="2025-08-11",
            horizon_days=1,
            species_filter="all",
            prediction_engine="ML_MODEL",
            areas_by_id=areas_by_id,
            precomputed_df=precomputed_df,
        )
        self.assertEqual(res_unavail["available_count"], 0)
        self.assertEqual(res_unavail["unavailable_count"], 30)
        geo_unavail = enrich_geojson_with_predictions(
            areas_geojson, res_unavail["records_by_area"], color_mode="yield_scale"
        )
        feat_unavail_0201 = [f for f in geo_unavail["features"] if f["properties"]["area_id"] == "0201"][0]["properties"]
        self.assertIsNone(feat_unavail_0201["predicted_yield_pcs_per_h"])
        self.assertEqual(feat_unavail_0201["abundance_class"], "NIEDOSTEPNY")
        self.assertFalse(feat_unavail_0201["is_available"])
        self.assertEqual(feat_unavail_0201["fill_color"], ABUNDANCE_CLASSES["NIEDOSTEPNY"]["rgba"])

        # 4. Rozdzielenie: ML_MODEL vs RULE_BASED_INDEX vs DEMO_MOCK
        res_rule = generate_predictions_for_date(
            target_date="2025-10-19",
            horizon_days=1,
            species_filter="all",
            prediction_engine="RULE_BASED_INDEX",
            areas_by_id=areas_by_id,
        )
        self.assertEqual(res_rule["prediction_engine"], "RULE_BASED_INDEX")
        self.assertEqual(res_rule["model_version"], "RULE_SUITABILITY_INDEX_v1.0")
        self.assertNotEqual(res_rule["model_version"], res_oct19["model_version"])
        self.assertIn("ML_MODEL", PREDICTION_SOURCE_METADATA)
        self.assertIn("RULE_BASED_INDEX", PREDICTION_SOURCE_METADATA)
        self.assertIn("DEMO_MOCK", PREDICTION_SOURCE_METADATA)

        # 5. Bezpośrednia weryfikacja 1:1 wartości na mapie z wywołaniem .joblib (6 powiatów w tym 0218 i 0217)
        ver_map = verify_map_predictions_against_direct_model(
            enriched_geojson=geo_oct19,
            target_date="2025-10-19",
            horizon_days=1,
            species_filter="all",
            sample_area_ids=("0201", "0206", "0208", "0213", "0218", "0217"),
        )
        self.assertTrue(ver_map["all_match"], f"Rozbieżność mapy z bezpośrednim modelem: {ver_map}")
        self.assertEqual(ver_map["checked_counties_count"], 6)

        saved_report = json.loads(ver_report_path.read_text(encoding="utf-8"))
        self.assertTrue(saved_report["verification_map_vs_direct_model_precomputed_2025_10_19_all"]["all_match"])
        self.assertTrue(saved_report["verification_map_vs_direct_model_live_h2_2025_10_25_borowik"]["all_match"])
        self.assertTrue(saved_report["source_separation_check"]["sources_strictly_separated"])

    def test_heldout_evaluation_and_error_analysis_grz17(self) -> None:
        """
        Weryfikuje końcową ocenę modelu i analizę błędów [GRZ-17]:
        - obecność `data/processed/heldout_error_analysis.json` i `docs/model_evaluation_and_errors.md`,
        - brak dostrajania do zbioru testowego (`retuned_on_test == False`),
        - pełne zestawienie wyników modelu z baseline'ami (N=127, 2025-10-13 .. 2025-11-02),
        - rozbicie błędów po horyzontach (H=1, 2, 3), regionach (30 powiatów) i klasach,
        - jawną informację o nieskalibrowanym charakterze regresji/indeksu oraz ograniczeniach w UI.
        """
        import json

        analysis_path = PROCESSED_DIR / "heldout_error_analysis.json"
        doc_path = ROOT_DIR / "docs" / "model_evaluation_and_errors.md"
        app_path = ROOT_DIR / "app.py"

        self.assertTrue(analysis_path.exists(), "Brak heldout_error_analysis.json")
        self.assertTrue(doc_path.exists(), "Brak docs/model_evaluation_and_errors.md")

        data = json.loads(analysis_path.read_text(encoding="utf-8"))
        scope = data["evaluation_scope"]
        self.assertFalse(scope["retuned_on_test"])
        self.assertEqual(scope["train_count"], 386)
        self.assertEqual(scope["test_count"], 127)
        self.assertEqual(scope["test_covered_counties"] + scope["test_uncovered_counties"], 30)

        # Porównanie ogólne z baseline'em
        ov_reg = data["overall_vs_baseline"]["regression"]
        self.assertLess(ov_reg["rf_model"]["mae_pcs_per_h"], ov_reg["baseline_powiat_mean"]["mae_pcs_per_h"])

        ov_cls = data["overall_vs_baseline"]["classification"]
        self.assertGreater(ov_cls["rf_model"]["macro_f1"], ov_cls["baseline_powiat_majority"]["macro_f1"])

        # Analiza po horyzontach H = 1, 2, 3
        horizons = data["error_by_horizon"]
        self.assertEqual([h["horizon_days"] for h in horizons], [1, 2, 3])
        self.assertTrue(horizons[0]["beats_powiat_cls_baseline_f1"])
        self.assertFalse(horizons[1]["beats_powiat_cls_baseline_f1"])

        # Analiza po regionach (wszystkie 30 powiatów) i najgorsze błędy
        self.assertEqual(len(data["error_by_region"]), 30)
        self.assertEqual(len(data["worst_error_cases_top10"]), 10)

        # Jawne zastrzeżenie o nieskalibrowanych prawdopodobieństwach
        cal = data["calibration_and_uncertainty_notes"]
        self.assertFalse(cal["raw_regression_is_calibrated_probability"])
        self.assertFalse(cal["confidence_score_is_calibrated_probability"])

        # Weryfikacja komunikatu uczciwości w aplikacji Streamlit
        app_text = app_path.read_text(encoding="utf-8")
        self.assertIn("skalibrowanego prawdopodobieństwa", app_text)
        self.assertIn("N = 127", app_text)

    def test_area_ranking_in_radius_grz21(self) -> None:
        """
        Weryfikuje ranking obszarów w zadanym promieniu [GRZ-21]:
        1. Lista uwzględnia promień, wynik i dostępność danych.
        2. Obliczanie odległości jest poprawne geodezyjnie (Haversine w EPSG:4326).
        3. Jawnie określono punkt odniesienia (centroid powiatu) i brak nawigacji drogowej.
        4. Obszary bez pokrycia danych nigdy nie trafiają na szczyt rankingu.
        """
        from src.config import REFERENCE_CITIES
        from src.data_loader import load_real_observations_bundle
        from src.prediction_service import generate_predictions_for_date, load_precomputed_predictions_df
        from src.ranking import DISTANCE_METHODOLOGY_NOTE, build_area_ranking

        doc_path = ROOT_DIR / "docs" / "area_ranking.md"
        self.assertTrue(doc_path.exists(), "Brak docs/area_ranking.md")

        # Test na syntetycznych rekordach z brakami (sprawdzenie spychania braków na koniec)
        synthetic_recs = [
            {
                "area_id": "0201",
                "area_name": "powiat bolesławiecki",
                "centroid_lat": 51.26,
                "centroid_lon": 15.56,
                "is_available": False,
                "predicted_yield_pcs_per_h": None,
            },
            {
                "area_id": "0264",
                "area_name": "m. Wrocław",
                "centroid_lat": 51.1079,
                "centroid_lon": 17.0385,
                "is_available": True,
                "predicted_yield_pcs_per_h": 14.5,
            },
            {
                "area_id": "0223",
                "area_name": "powiat wrocławski",
                "centroid_lat": 51.05,
                "centroid_lon": 17.00,
                "is_available": True,
                "predicted_yield_pcs_per_h": 21.0,
            },
        ]
        wroc_lat, wroc_lon = REFERENCE_CITIES["Wrocław (centrum regionu)"]
        res_30 = build_area_ranking(
            synthetic_recs,
            radius_km=30.0,
            origin_lat=wroc_lat,
            origin_lon=wroc_lon,
            origin_label="Wrocław",
        )
        self.assertFalse(res_30["is_road_navigation"])
        self.assertIn("centroidu", DISTANCE_METHODOLOGY_NOTE)
        self.assertIn("nie jest to nawigacja drogowa", DISTANCE_METHODOLOGY_NOTE)
        # 0201 (~105 km od Wrocławia) odfiltrowany przy promieniu 30 km
        self.assertEqual(res_30["total_in_radius"], 2)
        # Najwyższy wynik na 1. miejscu
        self.assertEqual(res_30["ranked_records"][0]["area_id"], "0223")
        self.assertEqual(res_30["ranked_records"][0]["rank_position"], 1)

        # Przy promieniu 150 km 0201 (brak danych) trafia na koniec, NIE na szczyt!
        res_150 = build_area_ranking(
            synthetic_recs,
            radius_km=150.0,
            origin_lat=wroc_lat,
            origin_lon=wroc_lon,
            origin_label="Wrocław",
        )
        self.assertEqual(res_150["total_in_radius"], 3)
        self.assertEqual(res_150["ranked_records"][-1]["area_id"], "0201")
        self.assertIsNone(res_150["ranked_records"][-1]["rank_position"])
        self.assertEqual(res_150["ranked_records"][-1]["rank_label"], "—")

        # Integracja na rzeczywistych danych z predykcji
        bundle = load_real_observations_bundle()
        precomputed_df = load_precomputed_predictions_df()
        pred_res = generate_predictions_for_date(
            target_date="2025-10-19",
            horizon_days=1,
            species_filter="all",
            prediction_engine="ML_MODEL",
            areas_by_id=bundle.areas_by_id,
            precomputed_df=precomputed_df,
        )
        real_rank = build_area_ranking(
            pred_res["records"],
            radius_km=45.0,
            origin_lat=wroc_lat,
            origin_lon=wroc_lon,
            origin_label="Wrocław",
        )
        self.assertGreater(real_rank["available_count"], 0)
        self.assertTrue(all(r["distance_km"] <= 45.0 for r in real_rank["ranked_records"]))
        app_text = (ROOT_DIR / "app.py").read_text(encoding="utf-8")
        self.assertIn("build_area_ranking", app_text)
        self.assertIn('enforce_radius_filter=(selected_county == "ALL")', app_text)
        self.assertNotIn("selected_region", app_text)

    def test_refresh_pipeline_and_staleness_grz20(self) -> None:
        """
        Weryfikuje bezpieczne odświeżanie danych i prognoz przed demonstracją [GRZ-20]:
        1. Obecność `refresh_manifest.json` oraz `docs/refresh_procedure.md`.
        2. Atomowy zapis nie nadpisuje poprawnych plików w razie błędu pobierania / pustych danych.
        3. Stare prognozy są jawnie oznaczane jako `STALE_ARCHIVE` (`is_stale = True`).
        4. Prognozy mają datę wystawienia (`generated_at`), datę docelową (`target_date`) i `model_version`.
        """
        import json
        import tempfile
        import pandas as pd
        from src.refresh_pipeline import (
            assess_predictions_freshness,
            atomic_write_via_temp,
            load_predictions_freshness_status,
            safe_refresh_weather_step,
        )

        manifest_path = PROCESSED_DIR / "refresh_manifest.json"
        doc_path = ROOT_DIR / "docs" / "refresh_procedure.md"
        preds_path = PROCESSED_DIR / "predictions.csv"

        self.assertTrue(manifest_path.exists(), "Brak refresh_manifest.json")
        self.assertTrue(doc_path.exists(), "Brak docs/refresh_procedure.md")

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(manifest["predictions_step"]["rows_count"], 4500)
        self.assertEqual(manifest["predictions_step"]["model_version"], "rf_pipeline_v1.0")
        self.assertIn("issued_at_max", manifest["predictions_step"])
        self.assertIn("target_date_max", manifest["predictions_step"])

        # Test oznaczania starych vs bieżących wyników
        stale_res = assess_predictions_freshness(preds_path, reference_date="2025-11-20")
        self.assertTrue(stale_res["is_stale"])
        self.assertEqual(stale_res["freshness_status"], "STALE_ARCHIVE")
        self.assertIsNotNone(stale_res["warning_message"])

        current_res = assess_predictions_freshness(preds_path, reference_date="2025-11-05")
        self.assertFalse(current_res["is_stale"])
        self.assertEqual(current_res["freshness_status"], "CURRENT")

        # Test atomowości: awaria zapisu/pobierania NIE nadpisuje poprawnego pliku
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_dir = Path(tmpdir)
            target = tmp_dir / "valid.txt"
            target.write_text("POPRAWNE_DANE", encoding="utf-8")

            with self.assertRaises(RuntimeError):
                def _failing_writer(p: Path) -> None:
                    p.write_text("USZKODZONE", encoding="utf-8")
                    raise RuntimeError("Symulowana awaria sieci")
                atomic_write_via_temp(target, _failing_writer)

            self.assertEqual(target.read_text(encoding="utf-8"), "POPRAWNE_DANE")

            # Test safe_refresh_weather_step przy pustym DataFrame
            weather_parquet = tmp_dir / "weather_daily.parquet"
            pd.DataFrame({"area_id": ["0201"], "date": ["2025-10-01"]}).to_parquet(weather_parquet, index=False)

            fail_status = safe_refresh_weather_step(
                fetcher_fn=lambda: pd.DataFrame(),
                weather_daily_path=weather_parquet,
                min_expected_rows=10,
            )
            self.assertEqual(fail_status["status"], "FAILED_PRESERVED_EXISTING")
            self.assertTrue(fail_status["preserved_existing"])
            self.assertEqual(len(pd.read_parquet(weather_parquet)), 1)

        ui_freshness = load_predictions_freshness_status(
            predictions_csv_path=preds_path,
            manifest_path=manifest_path,
            reference_date="2025-11-20",
        )
        self.assertTrue(ui_freshness["is_stale"])
        self.assertEqual(ui_freshness["freshness_status"], "STALE_ARCHIVE")
        self.assertEqual(ui_freshness["refreshed_at_utc"], manifest["refreshed_at_utc"])

        app_text = (ROOT_DIR / "app.py").read_text(encoding="utf-8")
        self.assertIn("load_predictions_freshness_status", app_text)
        self.assertIn("STALE_ARCHIVE", app_text)

    def test_result_and_data_quality_panel_grz18(self) -> None:
        """
        Weryfikuje panel informacji o wyniku i jakości danych [GRZ-18]:
        1. Panel pokazuje datę prognozy, datę danych i znaczenie wyniku (oraz koloru na mapie).
        2. Podano zakres treningu, pokrycie obszaru i ograniczenia dokładności lokalizacji.
        3. Wartość szt./h jest opisana jako szacunek z raportów.
        4. Brak danych (pogodowych 21d, taksacji BDL, raportów historycznych) i niewspierany gatunek
           mają czytelne komunikaty.
        5. Treść uwzględnia wynik GRZ-17, nie deklaruje lokalnej pewności statystycznej i nie obiecuje
           gwarantowanych zbiorów.
        """
        import pandas as pd

        from src.config import FORECAST_UI_SPECIES_OPTIONS, SUPPORTED_FORECAST_SPECIES
        from src.geo_utils import explain_map_color_for_record
        from src.prediction_service import (
            build_area_result_and_quality_info,
            generate_predictions_for_date,
            load_heldout_error_analysis,
            load_precomputed_predictions_df,
        )

        doc_path = ROOT_DIR / "docs" / "result_and_data_quality_panel.md"
        self.assertTrue(doc_path.exists(), "Brak docs/result_and_data_quality_panel.md")

        _, areas_by_id = load_areas_geojson(PROCESSED_DIR / "areas.geojson")
        precomputed_df = load_precomputed_predictions_df(PROCESSED_DIR / "predictions.csv")
        features_df = pd.read_parquet(PROCESSED_DIR / "features.parquet")
        heldout = load_heldout_error_analysis()
        self.assertIsNotNone(heldout)

        # 1. Scenariusz standardowy: 2025-10-19, H=1, all, powiat bolesławiecki (0201)
        pred_ok = generate_predictions_for_date(
            target_date="2025-10-19",
            horizon_days=1,
            species_filter="all",
            prediction_engine="ML_MODEL",
            areas_by_id=areas_by_id,
            precomputed_df=precomputed_df,
        )
        self.assertTrue(pred_ok["is_species_supported"])
        self.assertIsNone(pred_ok["unsupported_species_message"])

        info_0201 = build_area_result_and_quality_info(
            area_id="0201",
            pred_result=pred_ok,
            features_df=features_df,
            color_mode="yield_scale",
            heldout_analysis=heldout,
        )

        # (a) Daty, kolor i znaczenie wyniku
        sec1 = info_0201["dates_and_result_meaning"]
        self.assertEqual(sec1["forecast_target_date"], "2025-10-19")
        self.assertEqual(sec1["weather_data_cutoff_date"], "2025-10-18")
        self.assertEqual(sec1["weather_window_7d_range"], "2025-10-12 .. 2025-10-18")
        self.assertEqual(sec1["weather_window_21d_range"], "2025-09-28 .. 2025-10-18")
        self.assertIn("BDL", sec1["forest_bdl_data_version"])
        self.assertTrue(sec1["map_color_hex"].startswith("#"))
        self.assertIn("szt./h", sec1["map_color_meaning"])
        self.assertIn("szacunek z raportów", sec1["predicted_value_label"])

        # (b) Wartość szt./h opisana jako szacunek z raportów
        self.assertTrue(sec1["unit_is_estimate_from_reports"])
        self.assertEqual(sec1["target_unit"], "szt./h")
        self.assertIn("szacunkową", sec1["unit_explanation"].lower())
        self.assertIn("grzyby.pl", sec1["unit_explanation"].lower())

        # (c) Podgląd obszaru i cech pogodowych/siedliskowych
        sec2 = info_0201["area_weather_and_habitat_preview"]
        self.assertEqual(sec2["area_id"], "0201")
        self.assertEqual(sec2["history_completeness"], "COMPLETE")
        self.assertEqual(sec2["missing_weather_days_21d"], 0)
        self.assertIsNotNone(sec2["precip_lag_7d_mm"])
        self.assertIsNotNone(sec2["precip_lag_21d_mm"])
        self.assertIsNotNone(sec2["forest_cover_pct"])
        self.assertIsNotNone(sec2["pine_share_pct"])

        # (d) Zakres treningu, pokrycie obszaru raportami i ograniczenia dokładności lokalizacji
        sec3 = info_0201["training_scope_and_report_coverage"]
        self.assertEqual(sec3["training_period"], "2025-09-01 .. 2025-10-12")
        self.assertEqual(sec3["training_reports_count"], 386)
        self.assertEqual(sec3["heldout_test_period"], "2025-10-13 .. 2025-11-02")
        self.assertEqual(sec3["heldout_test_reports_count"], 127)
        self.assertEqual(sec3["county_total_reports"], 101)
        self.assertEqual(sec3["county_train_reports"], 85)
        self.assertEqual(sec3["county_test_reports"], 16)
        self.assertGreaterEqual(len(sec3["location_accuracy_limitations"]), 4)
        self.assertTrue(
            any("centroid" in lim.lower() or "powiat" in lim.lower() for lim in sec3["location_accuracy_limitations"])
        )

        # (e) Wynik GRZ-17, brak deklaracji lokalnej pewności statystycznej i brak gwarancji zbiorów
        sec5 = info_0201["grz17_trust_and_no_local_certainty"]
        self.assertFalse(sec5["local_statistical_certainty_declared"])
        self.assertIn("NIE WYZNACZONO", sec5["local_statistical_certainty_status"])
        self.assertIn("nie została wyznaczona", sec5["local_certainty_disclaimer"].lower())
        self.assertIn("nie gwarantuje udanych zbiorów", sec5["no_guaranteed_harvest_disclaimer"].lower())
        self.assertIn("20 szt./h", sec5["extreme_yield_underestimation_note"])
        self.assertIn("N_test = 16", sec5["county_evaluation_message"])

        # 2. Scenariusz z brakami danych BDL (0218 - powiat średzki) oraz 0 raportów historycznych (0217 - powiat strzeliński)
        info_0218 = build_area_result_and_quality_info(
            area_id="0218",
            pred_result=pred_ok,
            features_df=features_df,
            color_mode="region_bdl",
            heldout_analysis=heldout,
        )
        alerts_0218 = info_0218["missing_data_and_species_alerts"]
        self.assertFalse(alerts_0218["has_bdl_stand_data"])
        self.assertTrue(any("BDL" in m for m in alerts_0218["missing_data_messages"]))
        self.assertIn("BDL", info_0218["dates_and_result_meaning"]["map_color_meaning"])

        info_0217 = build_area_result_and_quality_info(
            area_id="0217",
            pred_result=pred_ok,
            features_df=features_df,
            color_mode="predictions",
            heldout_analysis=heldout,
        )
        alerts_0217 = info_0217["missing_data_and_species_alerts"]
        self.assertFalse(alerts_0217["has_historical_reports"])
        self.assertFalse(alerts_0217["has_test_reports"])
        self.assertTrue(any("BRAK HISTORYCZNYCH RAPORTÓW" in m for m in alerts_0217["missing_data_messages"]))

        # 3. Scenariusz z niepełnym oknem pogodowym 21d (2025-08-11 -> NIEDOSTEPNY) i szarym kolorem mapy
        pred_unavail = generate_predictions_for_date(
            target_date="2025-08-11",
            horizon_days=1,
            species_filter="all",
            prediction_engine="ML_MODEL",
            areas_by_id=areas_by_id,
            precomputed_df=precomputed_df,
        )
        info_unavail = build_area_result_and_quality_info(
            area_id="0201",
            pred_result=pred_unavail,
            features_df=features_df,
            color_mode="yield_scale",
            heldout_analysis=heldout,
        )
        self.assertFalse(info_unavail["missing_data_and_species_alerts"]["is_weather_history_complete"])
        self.assertEqual(info_unavail["dates_and_result_meaning"]["map_color_hex"], "#B4B4B0")
        self.assertIn("NIEDOSTĘPNY", info_unavail["dates_and_result_meaning"]["map_color_meaning"])
        self.assertTrue(
            any("BRAK DANYCH POGODOWYCH" in m for m in info_unavail["missing_data_and_species_alerts"]["missing_data_messages"])
        )

        # 4. Scenariusz z niewspieranym gatunkiem i horyzontem H=2 (spadek jakości wg GRZ-17)
        self.assertIn("unsupported_other", FORECAST_UI_SPECIES_OPTIONS)
        self.assertNotIn("unsupported_other", SUPPORTED_FORECAST_SPECIES)
        pred_unsupp = generate_predictions_for_date(
            target_date="2025-10-19",
            horizon_days=2,
            species_filter="opienka_miodowa",
            prediction_engine="ML_MODEL",
            areas_by_id=areas_by_id,
            precomputed_df=precomputed_df,
        )
        self.assertFalse(pred_unsupp["is_species_supported"])
        self.assertIsNotNone(pred_unsupp["unsupported_species_message"])
        self.assertIn("nie jest wspierany", pred_unsupp["unsupported_species_message"])

        info_unsupp = build_area_result_and_quality_info(
            area_id="0201",
            pred_result=pred_unsupp,
            features_df=features_df,
            color_mode="yield_scale",
            heldout_analysis=heldout,
        )
        self.assertFalse(info_unsupp["missing_data_and_species_alerts"]["is_species_supported"])
        self.assertIn("nie jest wspierany", info_unsupp["missing_data_and_species_alerts"]["species_status_message"])
        self.assertIn("SPADA PONIŻEJ", info_unsupp["grz17_trust_and_no_local_certainty"]["horizon_evaluation_message"])

        # 5. Weryfikacja explain_map_color_for_record dla 3 trybów kolorowania
        rec_sample = pred_ok["records"][0]
        for mode in ("yield_scale", "predictions", "region_bdl"):
            c_exp = explain_map_color_for_record(rec_sample, color_mode=mode)
            self.assertTrue(c_exp["hex"].startswith("#"))
            self.assertEqual(len(c_exp["rgba"]), 4)
            self.assertTrue(len(c_exp["explanation"]) > 20)

    def test_deployment_readiness_and_restart_grz19(self) -> None:
        """
        Weryfikuje przygotowanie pod hosting Streamlit Community Cloud i uruchomienie po restarcie [GRZ-19]:
        1. Kompletność artefaktów uruchomieniowych, zależności (`joblib`, `streamlit`) i konfiguracji `.streamlit/config.toml`.
        2. Przenośność ścieżek (niezależnie od `cwd`) oraz sekrety poza publicznym kodem (`get_app_setting`, `.gitignore`).
        3. Brak scrapingu i treningu przy odświeżeniu strony (analiza AST modułów runtime + trafienia w cache).
        4. Odtworzenie identycznych wyników 1:1 po symulowanym twardym restarcie i budżet pamięci RAM (< 250 MB).
        5. Obecność instrukcji wdrożenia i lokalnego uruchomienia awaryjnego na prezentację (`docs/deployment_and_runbook.md`, `scripts/run_local_presentation.ps1`).
        """
        import os

        from src.config import get_app_setting
        from src.deployment_check import run_full_deployment_readiness_audit

        runbook_doc = ROOT_DIR / "docs" / "deployment_and_runbook.md"
        ps_script = ROOT_DIR / "scripts" / "run_local_presentation.ps1"
        verify_script = ROOT_DIR / "scripts" / "verify_deployment_readiness.py"
        report_json = PROCESSED_DIR / "deployment_readiness_report.json"
        streamlit_cfg = ROOT_DIR / ".streamlit" / "config.toml"
        secrets_tpl = ROOT_DIR / ".streamlit" / "secrets.toml.example"
        req_txt = ROOT_DIR / "requirements.txt"

        self.assertTrue(runbook_doc.exists(), "Brak docs/deployment_and_runbook.md")
        self.assertTrue(ps_script.exists(), "Brak scripts/run_local_presentation.ps1")
        self.assertTrue(verify_script.exists(), "Brak scripts/verify_deployment_readiness.py")
        self.assertTrue(report_json.exists(), "Brak data/processed/deployment_readiness_report.json")
        self.assertTrue(secrets_tpl.exists(), "Brak .streamlit/secrets.toml.example")

        cfg_text = streamlit_cfg.read_text(encoding="utf-8")
        self.assertNotIn("headless = false", cfg_text)

        req_text = req_txt.read_text(encoding="utf-8")
        self.assertIn("streamlit", req_text)
        self.assertIn("joblib", req_text)

        runbook_text = runbook_doc.read_text(encoding="utf-8")
        self.assertIn("Streamlit Community Cloud", runbook_text)
        self.assertIn("Reboot app", runbook_text)
        self.assertIn("Plan B", runbook_text)

        # Sprawdzenie bezpiecznego pobierania ustawień poza kodem
        self.assertEqual(get_app_setting("NIEISTNIEJACY_KLUCZ_TESTOWY", "domyslny"), "domyslny")
        os.environ["TESTOWY_KLUCZ_GRZ19"] = "wartosc_env"
        try:
            self.assertEqual(get_app_setting("TESTOWY_KLUCZ_GRZ19", "domyslny"), "wartosc_env")
        finally:
            os.environ.pop("TESTOWY_KLUCZ_GRZ19", None)

        # Pełny audyt gotowości wdrożeniowej i symulacja restartu
        audit = run_full_deployment_readiness_audit()
        self.assertTrue(audit["all_checks_passed"], f"Audyt GRZ-19 nie przeszedł: {audit}")
        self.assertTrue(audit["artifacts_check"]["all_present"])
        self.assertTrue(audit["paths_and_secrets_check"]["paths_portable"])
        self.assertTrue(audit["paths_and_secrets_check"]["secrets_outside_public_code"])
        self.assertTrue(audit["no_scraping_or_training_check"]["no_scraping_or_network_imports_in_runtime"])
        self.assertTrue(audit["no_scraping_or_training_check"]["uses_streamlit_caching_in_app"])
        self.assertTrue(audit["restart_and_memory_check"]["cache_hit_on_page_refresh"])
        self.assertTrue(audit["restart_and_memory_check"]["restart_recovery_verified"])
        self.assertTrue(audit["restart_and_memory_check"]["within_streamlit_cloud_memory_budget"])

    def test_end_to_end_user_flow_and_edge_cases_grz23(self) -> None:
        """
        Weryfikuje cały przepływ użytkownika, przypadki brzegowe i zgodność liczb [GRZ-23]:
        1. Obecność dokumentacji scenariuszy (`docs/e2e_user_flow_verification.md`) i raportu `e2e_scenarios_report.json`.
        2. Zaliczenie wszystkich 10 scenariuszy E2E (`S01..S10`), w tym pustego filtra, braku pliku i nieaktualnej prognozy.
        3. Brak niezdefiniowanych symboli globalnych w `app.py` (`check_app_has_no_undefined_globals`).
        4. Zgodność 1:1 kluczowych liczb w UI z zapisanymi wynikami (`26.35`, `16.09`, `WYSYP=9`, `513/386/127`).
        5. Obecność samowystarczalnego 4-krokowego przewodnika bez pomocy autora w `app.py` i dokumentacji.
        """
        import json

        from src.e2e_flow_verifier import (
            check_app_has_no_undefined_globals,
            run_all_user_flow_scenarios,
        )

        doc_path = ROOT_DIR / "docs" / "e2e_user_flow_verification.md"
        report_path = PROCESSED_DIR / "e2e_scenarios_report.json"
        app_path = ROOT_DIR / "app.py"

        self.assertTrue(doc_path.exists(), "Brak docs/e2e_user_flow_verification.md")
        self.assertTrue(report_path.exists(), "Brak data/processed/e2e_scenarios_report.json")

        sym_res = check_app_has_no_undefined_globals(app_path)
        self.assertTrue(sym_res["passed"], f"Wykryto niezdefiniowane symbole w app.py: {sym_res}")

        flow_res = run_all_user_flow_scenarios()
        self.assertTrue(flow_res["all_passed"], f"Nie wszystkie scenariusze GRZ-23 przeszły: {flow_res}")
        self.assertEqual(flow_res["total_scenarios"], 10)
        self.assertEqual(flow_res["passed_scenarios"], 10)

        saved_report = json.loads(report_path.read_text(encoding="utf-8"))
        self.assertTrue(saved_report["all_passed"])
        self.assertEqual(saved_report["key_ui_numbers_verified"]["default_date_2025_10_19"]["max_yield_pcs_per_h"], 26.35)
        self.assertEqual(saved_report["key_ui_numbers_verified"]["default_date_2025_10_19"]["wysyp_counties_count"], 9)

        app_text = app_path.read_text(encoding="utf-8")
        self.assertIn("Jak przejść główny scenariusz prezentacji", app_text)
        self.assertIn("Pusty filtr przestrzenny", app_text)
        self.assertIn("FileNotFoundError", app_text)

    def test_reproducibility_and_demo_scenario_grz24(self) -> None:
        """
        Weryfikuje domknięcie projektu i scenariusz demonstracji [GRZ-24]:
        1. README zawiera kolejność kroków, wymagane zasoby, źródła danych i ograniczenia udostępniania.
        2. Scenariusz wystąpienia (`docs/demo_presentation_scenario.md`) określa role obu osób.
        3. Oznaczono wersję demonstracyjną (`is_demo = True`) oraz lokalne alternatywy awaryjne
           (`run_local_presentation.ps1` i `run_local_presentation.sh`).
        4. Zanonimizowany snapshot `reports_raw_518_ds.json` umożliwia odtworzenie bez `data/raw/`.
        """
        readme_path = ROOT_DIR / "README.md"
        scenario_path = ROOT_DIR / "docs" / "demo_presentation_scenario.md"
        sh_path = ROOT_DIR / "scripts" / "run_local_presentation.sh"
        ps1_path = ROOT_DIR / "scripts" / "run_local_presentation.ps1"
        snapshot_path = ROOT_DIR / "data" / "sample" / "reports_raw_518_ds.json"

        self.assertTrue(readme_path.exists())
        self.assertTrue(scenario_path.exists(), "Brak docs/demo_presentation_scenario.md")
        self.assertTrue(sh_path.exists(), "Brak scripts/run_local_presentation.sh")
        self.assertTrue(ps1_path.exists(), "Brak scripts/run_local_presentation.ps1")
        self.assertTrue(snapshot_path.exists(), "Brak data/sample/reports_raw_518_ds.json")

        readme_text = readme_path.read_text(encoding="utf-8")
        self.assertIn("build_reports_dataset.py", readme_text)
        self.assertIn("train_model.py", readme_text)
        self.assertIn("refresh_demo_data.py", readme_text)
        self.assertIn("reports_raw_518_ds.json", readme_text)
        self.assertIn("Ograniczenia udostępniania", readme_text)

        scenario_text = scenario_path.read_text(encoding="utf-8")
        self.assertIn("Tomasz", scenario_text)
        self.assertIn("Dawid", scenario_text)
        self.assertIn("is_demo = True", scenario_text)
        self.assertIn("run_local_presentation.sh", scenario_text)
        self.assertIn("run_local_presentation.ps1", scenario_text)


if __name__ == "__main__":
    unittest.main()
