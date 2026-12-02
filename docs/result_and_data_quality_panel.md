# Panel informacji o wyniku i jakości danych (`[GRZ-18] #18`)

> **Cel zadania (`[GRZ-18]`):** Wyjaśnić użytkownikowi w aplikacji, co dokładnie oznacza kolor poligonu na mapie, na jakich danych (i z jakich dat) opiera się wynik, jakie jest pokrycie raportami wybranego powiatu oraz jakie ograniczenia wynikają z oceny `[GRZ-17]` — bez deklarowania lokalnej pewności statystycznej i bez obiecywania gwarantowanych zbiorów.

---

## 1. Architektura i lokalizacja komponentu

| Element | Lokalizacja | Opis |
| :--- | :--- | :--- |
| **Funkcja wyjaśnienia koloru poligonu** | [`src/geo_utils.py`](../src/geo_utils.py) (`explain_map_color_for_record`) | Mapuje prognozę powiatu oraz aktywny tryb skali (`yield_scale`, `predictions`, `region_bdl`) na kod koloru `hex`, przedział legendy i pełne zdanie wyjaśniające znaczenie koloru (w tym szary kolor dla obszarów `NIEDOSTEPNY`). |
| **Serwis budowy danych panelu** | [`src/prediction_service.py`](../src/prediction_service.py) (`build_area_result_and_quality_info`) | Łączy prognozę modelu, cechy pogodowo-leśne z dnia odcięcia (`issued_at`), historyczne pokrycie raportami z `features.parquet` oraz statystyki błędu z `data/processed/heldout_error_analysis.json` (`[GRZ-17]`). |
| **Komponent UI w Streamlit** | [`app.py`](../app.py) (`render_result_and_data_quality_panel`) | Interaktywny panel pod mapą prognoz pozwalający wybrać dowolny z 30 powiatów i przejrzeć 4 sekcje informacyjne oraz komunikaty o brakach danych i niewspieranych gatunkach. |
| **Stałe komunikatów i ograniczeń** | [`src/config.py`](../src/config.py) (`UNIT_AS_REPORT_ESTIMATE_NOTE`, `LOCAL_STATISTICAL_CERTAINTY_DISCLAIMER`, `NO_GUARANTEED_HARVEST_DISCLAIMER`, `LOCATION_ACCURACY_LIMITATIONS_LIST`) | Ujednolicone komunikaty metodologiczne wyświetlane w panelu, tooltipach i ostrzeżeniach. |

---

## 2. Realizacja warunków ukończenia (`[GRZ-18]`)

### 2.1. Data prognozy, data danych i znaczenie wyniku oraz koloru (`Warunek #1`)
Dla każdego wybranego powiatu panel wyświetla:
1. **Próbkę koloru poligonu na mapie (`hex`) i jego znaczenie:**
   - W domyślnej 5-stopniowej skali `szt./h` (`> 30`, `20–30`, `12–20`, `5–12`, `< 5 szt./h`) wyjaśnia, w którym przedziale mieści się szacunek modelu i jak przekłada się to na klasę `BRAK / SREDNIO / WYSYP`.
   - Dla obszarów bez wystarczających danych pogodowych wyjaśnia, że neutralny szary kolor (`#B4B4B0`, `NIEDOSTEPNY`) oznacza brak pełnego 21-dniowego okna pogodowego (`NULL != 0.0 szt./h`).
2. **Komplet dat pochodzenia danych:**
   - **Data docelowa prognozy (`target_date`):** dzień, na który wystawiana jest prognoza ($t$),
   - **Data odcięcia danych pogodowych (`issued_at = feature_cutoff_date`):** $t_0 = t - H$ wraz z dokładnym przedziałem okna 7-dniowego (`[t_0 - 6, t_0]`) i 21-dniowego (`[t_0 - 20, t_0]`),
   - **Data danych leśnych i granic:** `BDL Lasy Państwowe / GUGiK PRG (stan 2026, pobrano 2026-11-08)`,
   - **Okres źródłowych raportów o zbiorach:** `2025-09-01 .. 2025-11-02 (N = 513 zweryfikowanych raportów z grzyby.pl)`.

### 2.2. Zakres treningu, pokrycie obszaru i ograniczenia dokładności lokalizacji (`Warunek #2`)
- **Zakres treningu i testu:**
  - `Train`: **`2025-09-01 .. 2025-10-12`** (`N = 386` raportów w `27 z 30` powiatów),
  - `Test Out-of-Time ([GRZ-17])`: **`2025-10-13 .. 2025-11-02`** (`N = 127` raportów w `21 z 30` powiatów; `9` powiatów bez obserwacji testowych).
- **Pokrycie wybranego powiatu raportami:** liczba raportów w powiecie ogółem, w `Train` i w `Test`, rozbicie na raporty z potwierdzoną miejscowością (`point_precise`) vs ogólnopowiatowe (`county_aggregate`), liczba pustych koszyków (`0.0 szt./h`), średnia historyczna oraz data ostatniego raportu.
- **4 jawne ograniczenia dokładności lokalizacji:**
  1. Jednostką predykcji i mapy jest **cały powiat (~665 km²)**, a nie konkretny las czy wydzielenie leśne.
  2. Współrzędne raportów z `grzyby.pl` wskazują środek najbliższej miejscowości (`point_precise`, 479/513) lub centroid powiatu (`county_aggregate`, 34/513), a nie punkt GPS w lesie.
  3. Pogoda i wilgotność gleby (`0–7 cm`) pochodzą z siatki reanalizy **ECMWF ERA5-Land (~9 × 9 km)** dla centroidu powiatu.
  4. Dane BDL są zagregowane do powiatu, a dla `12 z 30` powiatów brak szczegółowej taksacji gatunkowej BDL (`NULL != 0.0`).

### 2.3. Wartość `szt./h` opisana jako szacunek z raportów (`Warunek #3`)
- W pasku kontekstowym, podpisie mapy, tooltipie oraz w sekcji 1 panelu wartość w jednostce **`szt./h`** jest jawnie opisana jako **szacunkowa średnia wydajność zbioru (liczba owocników na 1 osobę w ciągu 1 godziny) wyznaczona na podstawie historycznych, dobrowolnych i zaokrąglanych deklaracji użytkowników portalu `grzyby.pl`**, a nie pomiar biomasy w lesie.

### 2.4. Czytelne komunikaty dla braku danych i niewspieranego gatunku (`Warunek #4`)
- **Brak danych pogodowych (`PARTIAL_HISTORY` / `NO_WEATHER_HISTORY`, np. `2025-08-11`):** żółty komunikat ostrzegawczy informujący, ile dni z 21-dniowego okna brakuje oraz dlaczego prognoza ma wartość `NULL` (`NIEDOSTEPNY`) zamiast `0.0 szt./h`.
- **Częściowy brak danych leśnych BDL (`has_bdl_stand_data == False`, 12 powiatów, np. `0218` pow. średzki):** komunikat wyjaśniający, że atrybuty gatunkowe BDL mają wartość `NULL`, a model używa ogólnej lesistości GUS i flagi braku BDL.
- **Brak raportów historycznych w powiecie (`0217` pow. strzeliński, `0262` m. Legnica) lub brak raportów w zbiorze testowym (`9/30` powiatów):** jawny komunikat o braku obserwacji terenowych i zastosowaniu fallbacku do średniej treningowej.
- **Niewspierany gatunek (`is_species_supported == False`, np. wybór `"unsupported_other"` w UI lub dowolnego gatunku spoza słownika 5 grup BDL):** czerwony/żółty alert wyjaśniający, że model nie wspiera tego gatunku, nie trenuje osobnych modeli dla pojedynczych gatunków i wyświetla wyłącznie ogólny szacunek tła powiatowego bez mnożnika (`1.00x`).

### 2.5. Uwzględnienie wyniku `[GRZ-17]`, zakaz deklarowania lokalnej pewności statystycznej i brak gwarancji zbiorów (`Warunek #5` i `Zakres`)
- **Zakaz deklarowania lokalnej pewności statystycznej:**
  - `local_statistical_certainty_declared = False`,
  - w tabeli podglądu powiatu oraz w sekcji 4 widnieje jawny status: **`Lokalna pewność statystyczna: NIE WYZNACZONO (brak lokalnego przedziału ufności i brak skalibrowanego prawdopodobieństwa)`**,
  - dawna kolumna `"Pewność"` w tabeli rankingu i w tooltipie została przemianowana na **`"Kompletność danych (heurystyka, brak pewności stat.)"`**.
- **Uwzględnienie wyników `[GRZ-17]` i brak obietnicy gwarantowanych zbiorów:**
  - Panel prezentuje błąd testowy z `[GRZ-17]` (`MAE = 14.67 szt./h`, `Spearman = +0.3662` na `N = 127`), ostrzega o systematycznym zaniżaniu dużych wysypów (`> 20 szt./h`: `MAE = 24.08 szt./h`, bias `-24.04 szt./h`), a przy wyborze horyzontu **`H = 2` lub `H = 3` dni** wyświetla ostrzeżenie, że klasyfikator spada poniżej prostego baseline'u powiatowego (`0.369–0.381 < 0.3918`).
  - Panel kończy się wyraźnym zastrzeżeniem: **prognoza nie obiecuje ani nie gwarantuje udanych zbiorów w lesie**.
