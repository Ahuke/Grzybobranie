#!/usr/bin/env python3
"""
Potok pobierania i parsowania wieloletnich raportów historycznych z portalu grzyby.pl
(sezony 2022–2026) dla województwa dolnośląskiego (`DS`, TERYT `02`) wraz z ekstrakcją
pełnego wektora gatunków i kontrolą jakości zgodną z `docs/reports_audit.md`.

Jak działa:
1. Odczytuje strony indeksowe sezonów `https://www.grzyby.pl/grzyby-{rok}.htm` (dozwolone w `robots.txt`),
   dzięki czemu automatycznie wykrywa dokładne zakresy dat archiwum `wystepowanie-YYYYMMDD-YYYYMMDD`
   (zarówno standardowe tygodnie poniedziałek–niedziela, jak i łączone okresy wiosenne/zimowe,
   np. `20240101-20240505`, `20240506-20240519`, `20241216-20241231`). Dla bieżącego roku bez pełnego
   indeksu uzupełnia brakujące tygodnie poniedziałek–niedziela.
2. Pobiera brakujące strony dla Dolnego Śląska (`-DS.htm`, a w cichych okresach wiosenno-zimowych bez
   osobnej podstrony wojewódzkiej — zbiorczą stronę `-ALL` `wystepowanie-YYYYMMDD-YYYYMMDD.htm`)
   z poszanowaniem serwera (`--delay-seconds 3.2`) i lokalnym cache'em w `data/raw/grzyby_html/` (gitignored).
3. Automatycznie wykrywa kodowanie znaków (`UTF-8` / `ISO-8859-2` / `Windows-1250`), aby polskie nazwy
   miesięcy (`paź`, `wrz`) i miejscowości parsowały się bezstratnie.
4. Parsuje wszystkie raporty do ustrukturyzowanego, zanonimizowanego zbioru
   `data/processed/reports_multiseason.parquet` (bez chronionych prawem autorskim tekstów komentarzy
   i bez nicków autorów), przypisując powiat TERYT `02*` w układzie `EPSG:2180` i oznaczając
   obserwacje pozaleśne/parkowe (`is_valid_for_training`).
"""

from __future__ import annotations

import argparse
from datetime import date, timedelta
import hashlib
import json
import os
from pathlib import Path
import re
import ssl
import sys
import time
from typing import Any
import urllib.error
import urllib.request

import geopandas as gpd
import pandas as pd
from shapely.geometry import Point

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.audit_grzyby_reports import resolve_teryt
from scripts.build_reports_dataset import (
    MONTHS_PL,
    _extract_duration_pieces_pickers_worminess,
    _normalize_species,
)
from src.config import PROCESSED_DIR, RAW_DIR, SAMPLE_DIR, get_app_setting

HTML_CACHE_ROOT = RAW_DIR / "grzyby_html"
DEFAULT_OUT_PARQUET = PROCESSED_DIR / "reports_multiseason.parquet"


def _load_dotenv_if_present(env_path: Path = ROOT_DIR / ".env") -> None:
    """Wczytuje zmienne z lokalnego pliku `.env` do `os.environ` (jeśli istnieje)."""
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip("'").strip('"')
        if k and k not in os.environ:
            os.environ[k] = v


def decode_grzyby_html(raw_bytes: bytes) -> str:
    """Bezstratnie dekoduje bajty HTML z grzyby.pl (obsługuje UTF-8, ISO-8859-2 i Windows-1250)."""
    head_ascii = raw_bytes[:3000].decode("ascii", errors="ignore").lower()
    if "iso-8859-2" in head_ascii:
        return raw_bytes.decode("iso-8859-2", errors="replace")
    if "windows-1250" in head_ascii or "cp1250" in head_ascii:
        return raw_bytes.decode("cp1250", errors="replace")
    try:
        return raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return raw_bytes.decode("iso-8859-2", errors="replace")


def generate_archive_weeks(
    years: list[int],
    month_start: int = 4,
    month_end: int = 12,
    after_date: date | None = None,
) -> list[tuple[date, date, str]]:
    """
    Generuje krotki `(monday_date, sunday_date, week_code)` w konwencji archiwum `grzyby.pl`
    (`YYYYMMDD-YYYYMMDD`, pełne tygodnie poniedziałek–niedziela).
    """
    weeks: list[tuple[date, date, str]] = []
    seen: set[str] = set()
    today = date.today()

    for yr in sorted(set(years)):
        d_first = date(yr, month_start, 1)
        cur_mon = d_first - timedelta(days=d_first.weekday())
        d_limit = min(date(yr, month_end, 28) + timedelta(days=3), today - timedelta(days=1))

        while cur_mon <= d_limit:
            cur_sun = cur_mon + timedelta(days=6)
            if after_date is not None and cur_mon <= after_date:
                cur_mon += timedelta(days=7)
                continue
            if cur_sun.year == yr or cur_mon.year == yr:
                if cur_sun.month >= month_start and cur_mon.month <= month_end:
                    code = f"{cur_mon.strftime('%Y%m%d')}-{cur_sun.strftime('%Y%m%d')}"
                    if code not in seen and cur_sun < today:
                        seen.add(code)
                        weeks.append((cur_mon, cur_sun, code))
            cur_mon += timedelta(days=7)
    return weeks


def _parse_week_code_dates(week_code: str) -> tuple[date, date] | None:
    m = re.match(r"^(\d{4})(\d{2})(\d{2})-(\d{4})(\d{2})(\d{2})$", week_code)
    if not m:
        return None
    y1, m1, d1, y2, m2, d2 = (int(g) for g in m.groups())
    try:
        return date(y1, m1, d1), date(y2, m2, d2)
    except ValueError:
        return None


def discover_archive_periods(
    years: list[int],
    month_start: int,
    month_end: int,
    voiv: str,
    headers: dict[str, str],
    ctx: ssl.SSLContext,
    delay_s: float = 3.2,
) -> list[dict[str, Any]]:
    """
    Odkrywa dokładne okresy archiwalne z `https://www.grzyby.pl/grzyby-{year}.htm` (cache'owane lokalnie),
    a dla lat/tygodni nieobjętych jeszcze stroną roczną uzupełnia tygodnie poniedziałek–niedziela.
    """
    today = date.today()
    index_dir = HTML_CACHE_ROOT / "index"
    index_dir.mkdir(parents=True, exist_ok=True)

    periods_map: dict[str, dict[str, Any]] = {}

    for yr in sorted(set(years)):
        idx_file = index_dir / f"grzyby-{yr}.html"
        idx_404 = index_dir / f"grzyby-{yr}.404"
        html_txt: str | None = None

        use_cache = idx_file.exists() and idx_file.stat().st_size > 500
        if use_cache and yr == today.year:
            age_hours = (time.time() - idx_file.stat().st_mtime) / 3600.0
            if age_hours > 24.0:
                use_cache = False

        if use_cache:
            html_txt = idx_file.read_text(encoding="utf-8", errors="replace")
        elif not (idx_404.exists() and yr < today.year):
            url = f"https://www.grzyby.pl/grzyby-{yr}.htm"
            req = urllib.request.Request(url, headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=20.0, context=ctx) as resp:
                    html_txt = decode_grzyby_html(resp.read())
                    idx_file.write_text(html_txt, encoding="utf-8")
                    print(f"  [INDEKS SEZONU] Pobrano {url} ({len(html_txt)//1024} KB)", flush=True)
            except urllib.error.HTTPError as err:
                if err.code == 404:
                    idx_404.write_text("404", encoding="utf-8")
                    print(f"  [INDEKS SEZONU] Brak strony grzyby-{yr}.htm (404) -> używam kalendarza tygodni.", flush=True)
                else:
                    print(f"  [UWAGA] Błąd HTTP {err.code} przy {url} -> używam kalendarza tygodni.", flush=True)
            except Exception as err:
                print(f"  [UWAGA] Błąd sieci przy {url}: {err} -> używam kalendarza tygodni.", flush=True)
            time.sleep(max(1.5, float(delay_s)))

        max_end_in_year: date | None = None
        found_in_year = 0
        if html_txt:
            matches = re.findall(r"wystepowanie-(\d{8}-\d{8})(?:-([A-Z]{2}))?\.htm", html_txt)
            by_code_voivs: dict[str, set[str]] = {}
            by_code_has_base: dict[str, bool] = {}
            for w_code, v_suf in matches:
                by_code_voivs.setdefault(w_code, set())
                if v_suf:
                    by_code_voivs[w_code].add(v_suf)
                else:
                    by_code_has_base[w_code] = True

            for w_code in sorted(by_code_voivs.keys()):
                parsed_d = _parse_week_code_dates(w_code)
                if not parsed_d:
                    continue
                d_start, d_end = parsed_d
                if d_end.year < yr and d_start.year < yr:
                    continue
                if max_end_in_year is None or d_end > max_end_in_year:
                    max_end_in_year = d_end
                # Filtr miesięcy: okres zahacza o przedział [month_start, month_end]
                if d_end.month < month_start or d_start.month > month_end:
                    continue
                voivs_listed = by_code_voivs[w_code]
                # Jeśli indeks wymienia jawnie podstrony wojewódzkie dla tego okresu i nie ma wśród nich DS,
                # to od razu wiemy, że należy sprawdzić tylko zbiorczą stronę bez sufiksu (jeśli istnieje).
                try_voiv_first = True
                if voivs_listed and (voiv not in voivs_listed):
                    try_voiv_first = False
                periods_map[w_code] = {
                    "start_date": d_start,
                    "end_date": d_end,
                    "week_code": w_code,
                    "year": yr,
                    "try_voiv_first": try_voiv_first,
                    "has_national_fallback": bool(by_code_has_base.get(w_code, True)),
                }
                found_in_year += 1

        # Uzupełnij brakujące tygodnie (gdy brak grzyby-{yr}.htm lub bieżący rok trwa dalej niż indeks)
        if found_in_year == 0 or (yr == today.year and (max_end_in_year is None or max_end_in_year < today - timedelta(days=7))):
            extra_weeks = generate_archive_weeks(
                [yr],
                month_start=month_start,
                month_end=month_end,
                after_date=max_end_in_year if found_in_year > 0 else None,
            )
            for d_mon, d_sun, w_code in extra_weeks:
                if w_code not in periods_map:
                    periods_map[w_code] = {
                        "start_date": d_mon,
                        "end_date": d_sun,
                        "week_code": w_code,
                        "year": yr,
                        "try_voiv_first": True,
                        "has_national_fallback": True,
                    }

    ordered = sorted(periods_map.values(), key=lambda x: x["week_code"])
    return ordered


def extract_multi_species_flags(latin_tags: list[str], desc_text: str) -> dict[str, bool]:
    """Wyciąga binarne flagi obecności 8 głównych grup gatunkowych z tagów łacińskich i opisu."""
    tags_low = " ".join(t.lower() for t in latin_tags)
    txt_low = (desc_text or "").lower()

    return {
        "has_borowik": any(k in tags_low for k in ("boletus_edulis", "boletus_pinophilus", "boletus_reticulatus"))
        or any(w in txt_low for w in ("borowik", "prawdziwk", "prawdziwek")),
        "has_podgrzybek": any(k in tags_low for k in ("imleria", "xerocomus", "xerocomellus"))
        or "podgrzyb" in txt_low,
        "has_kurka": "cantharellus" in tags_low or any(w in txt_low for w in ("kurk", "kurek", "pieprznik")),
        "has_maslak": "suillus" in tags_low or "maślak" in txt_low or "maslak" in txt_low,
        "has_kania": "macrolepiota" in tags_low or "kani" in txt_low,
        "has_kozlarz": "leccinum" in tags_low or any(w in txt_low for w in ("koźlarz", "kozlarz", "kozaki", "kozak")),
        "has_opienka": "armillaria" in tags_low or "opieńk" in txt_low or "opienk" in txt_low,
        "has_rydz": "lactarius_deliciosus" in tags_low or "lactarius_deterrimus" in tags_low or "rydz" in txt_low,
    }


def _detect_urban_park_harvest(latin_tags: list[str], desc_text: str, locality_label: str) -> bool:
    """Wykrywa pozaleśne zbiory trawnikowo-parkowe (np. czernidłak kołpakowaty w parku miejskim)."""
    tags_low = " ".join(t.lower() for t in latin_tags)
    txt_low = f"{desc_text or ''} {locality_label or ''}".lower()
    has_coprinus = "coprinus" in tags_low or "czernidłak" in txt_low or "czernidlak" in txt_low
    has_urban_kw = any(k in txt_low for k in ("park ", "parku ", "trawnik", "osiedl", "skwer"))
    return bool(has_coprinus and has_urban_kw)


def parse_single_grzyby_html(content: str, week_code: str, voiv: str = "DS") -> list[dict[str, Any]]:
    """Parsuje pojedynczą stronę tygodniową archiwum `grzyby.pl` do rozszerzonego, zanonimizowanego schematu v2."""
    suffix_part = f"-{voiv}" if voiv and voiv != "ALL" else ""
    canonical_base_url = f"https://www.grzyby.pl/wystepowanie/wystepowanie-{week_code}{suffix_part}.htm"
    blocks = re.findall(
        r'id="(DG\d+)"(.*?)(?=<div class="w3-row-padding[^>]*doniesienie-blok"|<footer|$)',
        content,
        re.S,
    )
    records: list[dict[str, Any]] = []
    for report_id, block in blocks:
        gmap = re.search(r"maps/place/([0-9.-]+)\+([0-9.-]+)/[^>]*>(.*?)</a>", block, re.S)
        lat = float(gmap.group(1)) if gmap else None
        lon = float(gmap.group(2)) if gmap else None
        locality_label = re.sub(r"&nbsp;|\s+", " ", gmap.group(3)).strip() if gmap else ""
        locality_label = re.sub(r"<[^>]+>", "", locality_label).strip()

        place_m = re.search(r"historyczne_z_miejsca/(\d+)/", block)
        place_id = place_m.group(1) if place_m else ""

        hdate_m = re.search(r'w3-text-align-right">\s*(\d+)\.([a-ząćęłńóśźżA-ZĄĆĘŁŃÓŚŹŻ]+)\s+(\d{4})\s*</div>', block)
        if hdate_m:
            day_s, mon_s, year_s = hdate_m.groups()
            mon_num = MONTHS_PL.get(mon_s.lower())
            harvest_date = f"{year_s}-{mon_num}-{int(day_s):02d}" if mon_num else ""
        else:
            harvest_date = ""

        pdate_m = re.search(r"(?:&middot;\s*|>)\s*(\d{4})\.(\d+)\.(\d+)\s+(\d{2}:\d{2})", block)
        publication_date = (
            f"{pdate_m.group(1)}-{int(pdate_m.group(2)):02d}-{int(pdate_m.group(3)):02d}" if pdate_m else ""
        )

        # Tymczasowy skrót SHA-256 autora wyłącznie do odfiltrowania duplikatów tego samego dnia/miejsca (bez zapisu nicka!)
        auth_m = re.search(r'/uzytkownicy/([^/"]+)/doniesienia/', block)
        author_raw = auth_m.group(1).strip() if auth_m else ""
        author_anon_hash = hashlib.sha256(author_raw.encode("utf-8")).hexdigest()[:12] if author_raw else ""

        desc_m = re.search(r'<span class="doniesienie-stanOpis">\(([0-9.]+)/h\)\s*(.*?)</span>', block, re.S)
        portal_rate = float(desc_m.group(1)) if desc_m else None
        desc_html = desc_m.group(2) if desc_m else ""
        latin_tags = re.findall(r"grzyby\.pl/gatunki/([A-Za-z0-9_-]+)\.htm", desc_html)
        desc_text = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", desc_html)).strip()

        duration_h, total_pieces, pickers_count, worminess_pct = _extract_duration_pieces_pickers_worminess(
            report_id=report_id,
            desc_text=desc_text,
            portal_rate=portal_rate or 0.0,
        )
        dom_sp = _normalize_species(latin_tags=latin_tags, desc_text=desc_text, yield_rate=portal_rate or 0.0)
        sp_flags = extract_multi_species_flags(latin_tags, desc_text)
        is_urban = _detect_urban_park_harvest(latin_tags, desc_text, locality_label)

        # Korekta (0/h) przy jawnie podanej dodatniej liczbie sztuk i czasie (zgodnie z build_reports_dataset.py)
        eff_yield = portal_rate
        if (
            portal_rate == 0.0
            and total_pieces is not None
            and total_pieces > 0
            and duration_h is not None
            and duration_h > 0.0
        ):
            eff_yield = round(float(total_pieces) / (float(duration_h) * float(pickers_count or 1)), 2)

        records.append(
            {
                "report_id": report_id,
                "page_scope": voiv,
                "source_url": f"{canonical_base_url}#{report_id}",
                "source_archive_week": week_code,
                "harvest_date": harvest_date,
                "publication_date": publication_date,
                "_author_hash": author_anon_hash,
                "place_id": place_id,
                "location_raw": locality_label,
                "lat": lat,
                "lon": lon,
                "yield_pcs_per_h": eff_yield,
                "portal_yield_pcs_per_h": portal_rate,
                "is_zero_harvest": bool(eff_yield == 0.0),
                "total_pieces": total_pieces,
                "harvest_duration_h": duration_h,
                "pickers_count": pickers_count,
                "worminess_pct": worminess_pct,
                "dominant_species": dom_sp,
                "species_latin_tags": ";".join(latin_tags),
                "is_urban_park_harvest": is_urban,
                **sp_flags,
            }
        )
    return records


def _get_snapshot_covered_weeks() -> set[str]:
    snap_path = SAMPLE_DIR / "reports_raw_518_ds.json"
    if not snap_path.exists():
        return set()
    try:
        rows = json.loads(snap_path.read_text(encoding="utf-8"))
        return {str(r.get("source_archive_week") or "") for r in rows if r.get("source_archive_week")}
    except Exception:
        return set()


def download_missing_periods(
    periods: list[dict[str, Any]],
    voiv: str,
    session_cookie: str,
    delay_s: float = 3.2,
    max_weeks: int | None = None,
) -> dict[str, int]:
    """Pobiera z wyczuciem (rate-limit 3–5 s + cache dyskowy) brakujące okresy archiwum z `grzyby.pl`."""
    ctx = ssl.create_default_context()
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AcademicMushroomPhenologyResearch/1.0",
    }
    if session_cookie:
        headers["Cookie"] = session_cookie if "=" in session_cookie else f"PHPSESSID={session_cookie}"

    snap_weeks = _get_snapshot_covered_weeks() if voiv == "DS" else set()
    fetched = 0
    cached = 0
    skipped_404 = 0
    unauth_warnings = 0

    target_periods = periods[:max_weeks] if max_weeks else periods
    total_n = len(target_periods)

    for idx_p, p_info in enumerate(target_periods, start=1):
        week_code = str(p_info["week_code"])
        yr_str = str(p_info["year"])
        yr_dir = HTML_CACHE_ROOT / voiv / yr_str

        out_voiv = yr_dir / f"wystepowanie-{week_code}-{voiv}.html"
        out_all = yr_dir / f"wystepowanie-{week_code}-ALL.html"
        out_none = yr_dir / f"wystepowanie-{week_code}.none"

        if week_code in snap_weeks or (out_voiv.exists() and out_voiv.stat().st_size > 500) or (out_all.exists() and out_all.stat().st_size > 500):
            cached += 1
            continue
        if out_none.exists():
            skipped_404 += 1
            continue

        candidate_targets: list[tuple[str, Path, str]] = []
        if p_info.get("try_voiv_first", True):
            candidate_targets.append(
                (f"https://www.grzyby.pl/wystepowanie/wystepowanie-{week_code}-{voiv}.htm", out_voiv, voiv)
            )
        if p_info.get("has_national_fallback", True):
            candidate_targets.append(
                (f"https://www.grzyby.pl/wystepowanie/wystepowanie-{week_code}.htm", out_all, "ALL")
            )

        saved_this_period = False
        abort_network = False

        for url, target_file, scope_tag in candidate_targets:
            req = urllib.request.Request(url, headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=25.0, context=ctx) as resp:
                    text = decode_grzyby_html(resp.read())
                    target_file.parent.mkdir(parents=True, exist_ok=True)
                    target_file.write_text(text, encoding="utf-8")
                    fetched += 1
                    saved_this_period = True
                    n_rep = len(re.findall(r'id="DG\d+"', text))
                    n_coords = len(re.findall(r"maps/place/[0-9.-]+\+[0-9.-]+/", text))
                    if n_rep > 0 and n_coords == 0:
                        unauth_warnings += 1
                    print(
                        f"  [{idx_p}/{total_n} POBRANO {scope_tag}] {week_code} "
                        f"(raporty: {n_rep}, z GPS: {n_coords})",
                        flush=True,
                    )
                    time.sleep(max(2.5, float(delay_s)))
                    break
            except urllib.error.HTTPError as http_err:
                time.sleep(max(2.0, float(delay_s)))
                if http_err.code == 404:
                    continue
                print(f"  [BŁĄD HTTP {http_err.code}] {url}: {http_err}", flush=True)
                abort_network = True
                break
            except Exception as err:
                print(f"  [BŁĄD SIECI] {url}: {err}", flush=True)
                abort_network = True
                break

        if abort_network:
            break
        if not saved_this_period:
            yr_dir.mkdir(parents=True, exist_ok=True)
            out_none.write_text("404", encoding="utf-8")
            skipped_404 += 1
            print(f"  [{idx_p}/{total_n} BRAK 404] {week_code}", flush=True)

    return {
        "fetched": fetched,
        "cached": cached,
        "skipped_404": skipped_404,
        "unauth_warnings": unauth_warnings,
    }


def build_multiseason_reports_parquet(
    out_parquet: Path = DEFAULT_OUT_PARQUET,
    areas_geojson_path: Path = PROCESSED_DIR / "areas.geojson",
) -> pd.DataFrame:
    """
    Zbiera wszystkie dostępne lokalnie zrzuty HTML (`data/raw/grzyby_html/DS/**` oraz `data/raw/grzybobrania od *.html`)
    oraz kanoniczny snapshot `data/sample/reports_raw_518_ds.json`, przypisuje powiaty Dolnego Śląska (`02*`)
    w `EPSG:2180`, filtruje wyłącznie rekordy z Dolnego Śląska i zapisuje zanonimizowany `reports_multiseason.parquet`.
    """
    all_records: list[dict[str, Any]] = []

    # 1. Istniejący zwalidowany snapshot z sezonu 2025 (518 rekordów)
    snap_path = SAMPLE_DIR / "reports_raw_518_ds.json"
    if snap_path.exists():
        snap_rows = json.loads(snap_path.read_text(encoding="utf-8"))
        for r in snap_rows:
            tags = [t for t in str(r.get("species_latin_tags") or "").split(";") if t]
            sp_flags = extract_multi_species_flags(tags, str(r.get("dominant_species") or ""))
            rate = r.get("portal_yield_pcs_per_h")
            is_urb = bool(r.get("is_urban_park_harvest", False))
            all_records.append(
                {
                    "report_id": str(r["report_id"]),
                    "page_scope": "DS",
                    "source_url": str(r.get("source_url") or ""),
                    "source_archive_week": str(r.get("source_archive_week") or ""),
                    "harvest_date": str(r.get("harvest_date") or ""),
                    "publication_date": str(r.get("publication_date") or ""),
                    "_author_hash": str(r.get("author_hash") or ""),
                    "place_id": str(r.get("place_id") or ""),
                    "location_raw": str(r.get("location_raw") or ""),
                    "lat": r.get("lat"),
                    "lon": r.get("lon"),
                    "yield_pcs_per_h": float(rate) if rate is not None else None,
                    "portal_yield_pcs_per_h": float(rate) if rate is not None else None,
                    "is_zero_harvest": bool(rate == 0.0),
                    "total_pieces": r.get("total_pieces"),
                    "harvest_duration_h": r.get("harvest_duration_h"),
                    "pickers_count": r.get("pickers_count"),
                    "worminess_pct": r.get("worminess_pct"),
                    "dominant_species": r.get("dominant_species"),
                    "species_latin_tags": str(r.get("species_latin_tags") or ""),
                    "is_urban_park_harvest": is_urb,
                    **sp_flags,
                }
            )

    # 2. Pobrane pliki HTML z data/raw/grzyby_html/DS/ oraz data/raw/grzybobrania od *.html
    ds_cache_dir = HTML_CACHE_ROOT / "DS"
    html_paths = (
        (sorted(ds_cache_dir.rglob("*.html")) if ds_cache_dir.exists() else [])
        + sorted(RAW_DIR.glob("grzybobrania od *.html"))
    )
    for hp in html_paths:
        m = re.search(r"(\d{8}-\d{8})(?:-([A-Z]+))?", hp.name)
        if not m:
            continue
        w_code = m.group(1)
        v_code = m.group(2) or "DS"
        txt = decode_grzyby_html(hp.read_bytes())
        all_records.extend(parse_single_grzyby_html(txt, week_code=w_code, voiv=v_code))

    # Deduplikacja po report_id (preferując rekordy posiadające współrzędne lat/lon)
    by_id: dict[str, dict[str, Any]] = {}
    for rec in all_records:
        rid = rec["report_id"]
        if rid not in by_id or (by_id[rid].get("lat") is None and rec.get("lat") is not None):
            by_id[rid] = rec

    df = pd.DataFrame(list(by_id.values()))
    if df.empty:
        return df

    df = df[df["harvest_date"].astype(str).str.match(r"^\d{4}-\d{2}-\d{2}$")].copy()
    df = df[df["yield_pcs_per_h"].notna() & (df["yield_pcs_per_h"] >= 0.0)].copy()

    # Przypisanie przestrzenne do powiatu Dolnego Śląska (TERYT 02*) w układzie metrycznym EPSG:2180
    df["sjoin_area_id"] = None
    df["sjoin_region_name"] = None
    area_name_by_id: dict[str, str] = {}

    if areas_geojson_path.exists():
        areas_gdf = gpd.read_file(areas_geojson_path).to_crs("EPSG:2180")
        areas_gdf["area_id"] = areas_gdf["area_id"].astype(str).str.zfill(4)
        area_name_by_id = dict(zip(areas_gdf["area_id"], areas_gdf["area_name"].astype(str)))

        has_coords = df["lat"].notna() & df["lon"].notna()
        if has_coords.any():
            sub = df[has_coords][["report_id", "lat", "lon"]].copy()
            pts_gdf = gpd.GeoDataFrame(
                sub,
                geometry=[Point(float(lo), float(la)) for la, lo in zip(sub["lat"], sub["lon"])],
                crs="EPSG:4326",
            ).to_crs("EPSG:2180")
            joined = gpd.sjoin(
                pts_gdf,
                areas_gdf[["area_id", "area_name", "geometry"]],
                how="left",
                predicate="within",
            )
            joined = joined[~joined.index.duplicated(keep="first")]
            df.loc[joined.index, "sjoin_area_id"] = joined["area_id"].values
            df.loc[joined.index, "sjoin_region_name"] = joined["area_name"].values

    # Rozstrzygnięcie granic i filtracja wyłącznie do woj. dolnośląskiego (02*)
    final_aids: list[str | None] = []
    final_names: list[str | None] = []
    for _, row in df.iterrows():
        loc_raw = str(row.get("location_raw") or "").strip()
        sj_aid = str(row["sjoin_area_id"]).zfill(4) if pd.notna(row["sjoin_area_id"]) and row["sjoin_area_id"] else ""
        txt_aid = resolve_teryt(loc_raw) or ""

        if txt_aid and sj_aid and txt_aid != sj_aid:
            if loc_raw == "pow. wrocławski" and sj_aid == "0264":
                chosen_aid = "0223"
            else:
                chosen_aid = sj_aid
        elif sj_aid:
            chosen_aid = sj_aid
        elif txt_aid and str(row.get("page_scope")) == "DS":
            chosen_aid = txt_aid
        else:
            chosen_aid = ""

        if chosen_aid.startswith("02") and chosen_aid in area_name_by_id:
            final_aids.append(chosen_aid)
            final_names.append(area_name_by_id.get(chosen_aid))
        else:
            final_aids.append(None)
            final_names.append(None)

    df["area_id"] = final_aids
    df["region_name"] = final_names

    # Zachowaj wyłącznie rekordy leżące w woj. dolnośląskim (eliminuje inne województwa ze stron zbiorczych -ALL)
    df = df[df["area_id"].notna()].copy()
    df["voivodeship_code"] = "DS"

    # Kontrola jakości treningowej (duplikaty tego samego dnia/autora/miejsca, parki miejskie, ekstremalne outliery)
    df.sort_values(["harvest_date", "report_id"], inplace=True)
    seen_author_day_place: set[tuple[str, str, str]] = set()
    valid_flags: list[bool] = []
    quality_statuses: list[str] = []

    for _, row in df.iterrows():
        a_hash = str(row.get("_author_hash") or "")
        p_id = str(row.get("place_id") or "")
        h_dt = str(row["harvest_date"])
        y_val = float(row["yield_pcs_per_h"])
        dur_v = row.get("harvest_duration_h")
        has_dur = dur_v is not None and not pd.isna(dur_v) and float(dur_v) > 0.0

        dup_key = (a_hash, h_dt, p_id) if (a_hash and p_id) else None
        if dup_key and dup_key in seen_author_day_place:
            valid_flags.append(False)
            quality_statuses.append("EXCLUDED_SAME_DAY_AUTHOR_PLACE_DUPLICATE")
            continue
        if dup_key:
            seen_author_day_place.add(dup_key)

        if bool(row.get("is_urban_park_harvest", False)):
            valid_flags.append(False)
            quality_statuses.append("EXCLUDED_URBAN_NON_FOREST")
        elif y_val > 200.0 and not has_dur:
            valid_flags.append(False)
            quality_statuses.append("EXCLUDED_EXTREME_UNVERIFIED_OUTLIER")
        else:
            valid_flags.append(True)
            quality_statuses.append("VALID")

    df["is_valid_for_training"] = valid_flags
    df["quality_status"] = quality_statuses

    # Usuń kolumny pomocnicze i skrót autora przed zapisem do Parquet
    df.drop(columns=["_author_hash", "sjoin_area_id", "sjoin_region_name", "page_scope"], errors="ignore", inplace=True)

    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_parquet, index=False)
    return df


def main() -> int:
    _load_dotenv_if_present()
    parser = argparse.ArgumentParser(description="Wieloletni pobieracz i parser raportów grzyby.pl (Dolny Śląsk)")
    parser.add_argument("--years", nargs="+", type=int, default=[2022, 2023, 2024, 2025, 2026])
    parser.add_argument("--months", nargs=2, type=int, default=[4, 12], metavar=("START_M", "END_M"))
    parser.add_argument("--voiv", type=str, default="DS", help="Kod województwa na grzyby.pl (domyślnie DS)")
    parser.add_argument("--delay-seconds", type=float, default=3.2, help="Grzeczne opóźnienie między zapytaniami (3-5 s)")
    parser.add_argument("--max-weeks", type=int, default=None)
    parser.add_argument("--parse-only", action="store_true", help="Tylko sparsuj już posiadane pliki lokalne")
    args = parser.parse_args()

    if not args.parse_only:
        cookie = get_app_setting("GRZYBY_SESSION_COOKIE", "")
        if not cookie:
            print(
                "[UWAGA] Brak zmiennej GRZYBY_SESSION_COOKIE w pliku .env!\n"
                "Przechodzę do parsowania już posiadanych lokalnie danych...",
                flush=True,
            )
        else:
            ctx = ssl.create_default_context()
            headers = {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AcademicMushroomPhenologyResearch/1.0",
                "Cookie": cookie if "=" in cookie else f"PHPSESSID={cookie}",
            }
            periods = discover_archive_periods(
                years=args.years,
                month_start=args.months[0],
                month_end=args.months[1],
                voiv=args.voiv,
                headers=headers,
                ctx=ctx,
                delay_s=args.delay_seconds,
            )
            print(
                f"Wykryto {len(periods)} okresów archiwalnych dla woj. {args.voiv} (lata {args.years}, mies. {args.months[0]}..{args.months[1]})...",
                flush=True,
            )
            stats = download_missing_periods(
                periods=periods,
                voiv=args.voiv,
                session_cookie=cookie,
                delay_s=args.delay_seconds,
                max_weeks=args.max_weeks,
            )
            print(f"Podsumowanie pobierania: {stats}", flush=True)

    df = build_multiseason_reports_parquet()
    valid_n = int(df["is_valid_for_training"].sum()) if "is_valid_for_training" in df.columns else len(df)
    by_year = df["harvest_date"].str.slice(0, 4).value_counts().sort_index().to_dict() if not df.empty else {}
    print(
        f"Zapisano zbiór wieloletni: {DEFAULT_OUT_PARQUET}\n"
        f"  Łącznie rekordów DS: {len(df)} (w tym valid do treningu: {valid_n})\n"
        f"  Z dokładnym GPS: {int((df['lat'].notna() & df['lon'].notna()).sum())}\n"
        f"  Zakres dat: {df['harvest_date'].min()} .. {df['harvest_date'].max()}\n"
        f"  Rozkład roczny: {by_year}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
