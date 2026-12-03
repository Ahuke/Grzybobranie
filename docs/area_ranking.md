# Ranking obszarów w zadanym promieniu (`[GRZ-21] #21`)

> **Cel:** Ułatwić użytkownikowi wybór pobliskiego powiatu na podstawie prognozy wysypu, odległości od punktu startowego oraz dostępności danych.

---

## 1. Sposób mierzenia odległości i CRS (`Warunek #2 i #3`)

- **Metoda obliczeniowa:** Geodezyjna odległość w linii prostej (**wzór Haversine**, promień Ziemi $R = 6371{,}0088\text{ km}$) na współrzędnych geograficznych **`EPSG:4326`** (WGS84), zaimplementowana w `src/geo_utils.py` (`haversine_km`) i używana przez `src/ranking.py` (`build_area_ranking`).
- **Punkt odniesienia dla obszaru:** Odległość jest mierzona od wybranego miasta startowego (`REFERENCE_CITIES`, np. Wrocław, Legnica, Jelenia Góra, Wałbrzych) do **środka geometrycznego (centroidu) powiatu**, a nie do jego granicy administracyjnej ani konkretnego parkingu leśnego.
- **Wyraźne rozróżnienie (`Warunek #4`):** Funkcja nazywa się wprost **Rankingiem obszarów w zadanym promieniu** i **nie jest nawigacją drogową** ani wyznaczaniem czasu przejazdu samochodem (co pozostaje w Post-MVP).

---

## 2. Reguły sortowania i ochrona przed brakiem danych (`Warunek #1 i #5`)

1. **Filtrowanie promienia:** Do rankingu trafiają wyłącznie powiaty, których centroid mieści się w zadanym promieniu (`distance_km <= radius_km`, np. `30 km` lub `60 km`).
2. **Kolejność rankingowa:**
   - Najpierw umieszczane są powiaty z **dostępnymi danymi** (`is_available == True` oraz `predicted_yield_pcs_per_h != NULL`), posortowane malejąco po prognozowanej wydajności (`szt./h`), a przy remisie rosnąco po odległości (`km`). Otrzymują pozycje `#1, #2, ...`.
   - Powiaty **bez pokrycia danych** (`NIEDOSTĘPNY` / `PARTIAL_HISTORY` / `NULL`) są **zawsze spychane na koniec listy** z pozycją `—` i **nigdy nie trafiają na szczyt rankingu**.
