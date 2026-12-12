# Wspólny scenariusz wystąpienia i demonstracji (`[GRZ-24]`)

> **Forma zaliczenia:** Pokaz działającej aplikacji na żywo (`https://grzybobranie.streamlit.app/`, wersja **v2**) + omówienie wyników na podstawie sprawozdania projektowego (`docs/sprawozdanie_projektowe.md`).  
> **Zespół:** **Tomasz Broda (`T7hom`)** oraz **Dawid Leśniak (`Ahuke`)**  
> **Czas wystąpienia:** ~10–12 minut (część badawczo-danowa + część modelowo-aplikacyjna + pytania)

---

## 1. Środowiska demonstracyjne i Plan B na wypadek awarii hostingu (`Warunek #5`)

| Wariant | Adres / Polecenie | Rola na prezentacji |
|---|---|---|
| **1. Wersja główna (Chmura — `v2`)** | **`https://grzybobranie.streamlit.app/`** *(Streamlit Community Cloud)* | Domyślny pokaz na żywo (`app.py`): prognoza na żywo `+7 dni`, lokalizacja/GPS, 638 lasów BDL i 5 modeli gatunków. *Przed zajęciami warto otworzyć link 5 min wcześniej w celu wybudzenia kontenera.* |
| **2. Alternatywa lokalna (Plan B — Windows)** | `.\scripts\run_local_presentation.ps1` *(lub `streamlit run app.py`)* | Natychmiastowe uruchomienie z lokalnego dysku na `http://localhost:8501` w razie braku internetu lub awarii chmury. |
| **3. Alternatywa lokalna (Plan B — macOS/Linux)** | `./scripts/run_local_presentation.sh` | Odpowiednik skryptu awaryjnego na macOS/Linux (weryfikuje artefakty i startuje Streamlit). |
| **4. Klasyczny dashboard audytowy (`v1`) + tryb `MOCK`** | `streamlit run app_v1_classic.py` *(przełącznik `[DEMO] Próbka interfejsu (Sprint 1)`, `data/demo/`, `is_demo = True`)* | Wersja klasyczna MVP z audytem 1:1 oraz wyraźnie oznaczoną pomarańczowym banerem próbką `is_demo = True` (nigdy nie mieszaną z predykcjami produkcyjnymi). |

---

## 2. Podział ról i przebieg wystąpienia (`Warunek #4`)

### Część I — Tomasz (`T7hom`, ~5 min): Dane, GIS, EDA, Protokół i Ewaluacja
1. **Problem, źródła danych i czyszczenie (`[GRZ-03]`–`[GRZ-10]`):**
   - Ewolucja zbioru: od pilotażu jesień `2025` (`518` $\rightarrow$ `513` raportów z `grzyby.pl` + `30` powiatów Dolnego Śląska + `2 910` rekordów Open-Meteo ERA5-Land) po rozszerzenie wielosezonowe `2022–2025` (`3 523` unikalne obserwacje).
   - Rozróżnienie `NULL` vs `0.0 szt./h` oraz unikanie pozornej dokładności (`point_precise` vs `county_aggregate` w `v1`, a następnie fizyczna warstwa **638 kompleksów leśnych BDL** w `v2`).
2. **Odkrycia z EDA (`docs/eda_and_lag_analysis.md`):**
   - **Obfitość raportów $\neq$ obfitość grzybów:** w weekendy jest **2,61× więcej raportów**, ale mediana wydajności jest identyczna (`15,0` vs `15,0 szt./h`, $p = 0{,}7259$).
   - **Efekt opóźnienia (*Lag Effect*):** liczba dni deszczowych w oknie 14–21 dni (`rainy_days_lag_21d`: $\rho = +0{,}368, p < 10^{-12}$) jest znacznie silniejszym sygnałem niż surowa suma milimetrów z ostatnich 7 dni ($r = -0{,}101$).
3. **Protokół czasowy, baseline i granice zaufania (`[GRZ-13]`, `[GRZ-17]`):**
   - Sztywny podział *Out-of-Time* (`Train = 386`, `Test = 127`) i cechy *Point-in-Time* (`issued_at = t - H`).
   - Uczciwa ocena ograniczeń `v1` (degradacja klasyfikatora na `H = 2, 3`, zaniżanie skrajnych wysypów `100 szt./h`) oraz motywacja przejścia na model `v2` z więzami monotonicznymi.

### Część II — Dawid (`Ahuke`, ~5 min): Model v2, Prognoza na Żywo `+7 dni` i Mapa 638 Lasów BDL
1. **Architektura Modelu v2 (`hgb_multiseason_v2.1` + 5 klasyfikatorów gatunków):**
   - `HistGradientBoostingRegressor` z transformacją `log1p/expm1` i więzami monotonicznymi `monotonic_cst` (więcej opadu/wilgotności = wyższa prognoza, mróz = spadek: jesień sucha `1,38` vs mokra `21,31` vs mróz `0,22 szt./h`).
   - Wyniki *Leave-2025-Out* (`2022–2024` $\rightarrow$ `2025`, $N = 775$): `MAE = 12,20 szt./h`, `Spearman = +0,4908`, `ROC-AUC` gatunków `0,63–0,74`.
2. **Pokaz aplikacji v2 na żywo (`https://grzybobranie.streamlit.app/`, układ `1 → 2 → 3`):**
   - **Krok 1 (Lokalizacja):** wpisanie miejscowości/powiatu (lub kliknięcie **Użyj mojego GPS** w `location_service.py`).
   - **Krok 2 (Oś 8 dni na żywo):** kliknięcie kafelków **Dziś .. +7 dni** zasilanych na żywo z Open-Meteo (`live_weather.py`) + pokaz trybów *Wybrany dzień* oraz *Archiwum zbiorów*.
   - **Krok 3 (Werdykt + 638 lasów BDL):** 3 karty odpowiedzi (*Werdykt*, *Najlepszy las + weekend*, *5 gatunków*) oraz interaktywna mapa **638 fizycznych kompleksów leśnych BDL** (miasta i pola wycięte, bezpośrednia **pinezka do Google Maps**).
3. **Jakość danych i tryb klasyczny / awaryjny:**
   - Wskazanie panelu bocznego z opcjami zaawansowanymi, informacjami o ograniczeniach (`GRZ-17`, `GRZ-18`) oraz opcjonalnie klasycznego dashboardu audytowego (`app_v1_classic.py`).

---

## 3. Krótka lista odpowiedzi na pytania prowadzącego (Q&A)

- **Dlaczego w bazie są lata 2022–2025, a w audycie MVP była jesień 2025?** — W Sprincie 1–2 zamroziliśmy 9 tygodni jesieni 2025 (`513` raportów) do szybkiego audytu, prototypu i porównania baseline'ów; następnie w `v2` rozszerzyliśmy ten sam zwalidowany potok na sezony `2022–2025` (`3 523` obserwacje), co pozwoliło wytrenować 5 osobnych klasyfikatorów gatunkowych.
- **Jak działa prognoza na „Dziś .. +7 dni” bez przecieku?** — Dla przeszłości używamy ściśle archiwalnych okien `[t - k, t - 1]`, a dla dni bieżących i przyszłych (`Dziś .. +7 dni`) łączymy ostatnie 21 dni obserwacji z prognozą pogody Open-Meteo (`src/live_weather.py`).
- **Czy `Pewność` / `class_probabilities` to skalibrowane prawdopodobieństwo?** — Dla regresji i wskaźnika dopasowania siedliska jawnie zaznaczamy w aplikacji i dokumentacji, że są to szacunki/wskaźniki heurystyczne, a nie gwarancja zbioru w lesie.
