"""
Moduł rankingu obszarów w zadanym promieniu od punktu startowego [GRZ-21].

Zasady metodologiczne:
1. Funkcja jest jawnie nazwana **rankingiem obszarów**, a nie nawigacją drogową.
2. Odległość liczona jest metodą geodezyjną (wzór Haversine na kuli ziemskiej w układzie
   WGS84 `EPSG:4326`, promień Ziemi R = 6371.0088 km) w linii prostej od wybranego punktu
   startowego do **środka geometrycznego (centroidu) powiatu**.
3. Obszary bez pokrycia danych (`is_available == False` lub `predicted_yield_pcs_per_h is None`)
   nigdy nie trafiają na szczyt rankingu — są zawsze spychane na jego koniec.
"""

from __future__ import annotations

from typing import Any, Iterable
from src.geo_utils import haversine_km

RANKING_TITLE = "Ranking obszarów w zadanym promieniu"
DISTANCE_METHODOLOGY_NOTE = (
    "Ranking obszarów (nie jest to nawigacja drogowa): odległość geodezyjna w linii prostej "
    "(wzór Haversine w układzie EPSG:4326) mierzona od wybranego punktu startowego do "
    "środka geometrycznego (centroidu) powiatu."
)


def build_area_ranking(
    records: Iterable[dict[str, Any]],
    radius_km: float,
    origin_lat: float | None = None,
    origin_lon: float | None = None,
    origin_label: str = "Punkt startowy",
    enforce_radius_filter: bool = True,
) -> dict[str, Any]:
    """
    Buduje uporządkowany ranking obszarów spełniających zadany promień:
    - Jeśli podano `origin_lat` i `origin_lon` oraz rekord posiada `centroid_lat`/`centroid_lon`,
      przelicza odległość geodezyjną `haversine_km`; w przeciwnym razie korzysta z `distance_km`.
    - Obszary z dostępnymi danymi sortowane są malejąco po `predicted_yield_pcs_per_h`,
      a przy remisie rosnąco po odległości `distance_km`.
    - Obszary bez pokrycia danych (`not is_available` lub `predicted_yield_pcs_per_h is None`)
      trafiają zawsze na koniec listy i nie otrzymują pozycji rankingowej (`rank_position = None`).
    """
    enriched: list[dict[str, Any]] = []

    for rec in records:
        item = dict(rec)
        if (
            origin_lat is not None
            and origin_lon is not None
            and item.get("centroid_lat") is not None
            and item.get("centroid_lon") is not None
        ):
            dist = haversine_km(
                float(origin_lat),
                float(origin_lon),
                float(item["centroid_lat"]),
                float(item["centroid_lon"]),
            )
        else:
            dist = float(item.get("distance_km", 0.0))

        item["distance_km"] = round(float(dist), 1)
        item["in_radius"] = bool(dist <= float(radius_km))

        if enforce_radius_filter and not item["in_radius"]:
            continue

        is_avail = bool(item.get("is_available", False)) and (
            item.get("predicted_yield_pcs_per_h") is not None
        )
        item["has_ranking_data"] = is_avail
        enriched.append(item)

    available = [r for r in enriched if r["has_ranking_data"]]
    unavailable = [r for r in enriched if not r["has_ranking_data"]]

    # Sortowanie: najwyższy wynik na górze, przy remisie bliższy powiat wyżej
    available.sort(
        key=lambda r: (
            -float(r["predicted_yield_pcs_per_h"]),
            float(r["distance_km"]),
            str(r.get("area_id", "")),
        )
    )
    # Obszary bez danych posortowane po odległości, zawsze na końcu
    unavailable.sort(
        key=lambda r: (
            float(r["distance_km"]),
            str(r.get("area_id", "")),
        )
    )

    ranked_rows: list[dict[str, Any]] = []
    for idx, r in enumerate(available, start=1):
        r["rank_position"] = idx
        r["rank_label"] = f"#{idx}"
        ranked_rows.append(r)

    for r in unavailable:
        r["rank_position"] = None
        r["rank_label"] = "—"
        ranked_rows.append(r)

    return {
        "title": RANKING_TITLE,
        "origin_label": origin_label,
        "radius_km": float(radius_km),
        "distance_target_point": "centroid powiatu (środek geometryczny obszaru w EPSG:4326)",
        "distance_method": "geodezyjna Haversine (linia prosta, R=6371.0088 km)",
        "is_road_navigation": False,
        "methodology_note": DISTANCE_METHODOLOGY_NOTE,
        "total_in_radius": len(ranked_rows),
        "available_count": len(available),
        "unavailable_count": len(unavailable),
        "ranked_records": ranked_rows,
    }
