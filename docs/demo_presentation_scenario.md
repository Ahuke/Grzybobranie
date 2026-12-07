# Wspólny scenariusz wystąpienia i demonstracji (`[GRZ-24]`)

> **Forma zaliczenia:** Pokaz działającej aplikacji na żywo (`https://grzybobranie.streamlit.app/`) + omówienie wyników na podstawie sprawozdania projektowego (`docs/sprawozdanie_projektowe.md`).  
> **Zespół:** **Tomasz Broda (`T7hom`)** oraz **Dawid Leśniak (`Ahuke`)**  
> **Czas wystąpienia:** ~10–12 minut (część badawczo-danowa + część modelowo-aplikacyjna + pytania)

---

## 1. Środowiska demonstracyjne i Plan B na wypadek awarii hostingu (`Warunek #5`)

| Wariant | Adres / Polecenie | Rola na prezentacji |
|---|---|---|
| **1. Wersja główna (Chmura)** | **`https://grzybobranie.streamlit.app/`** *(Streamlit Community Cloud)* | Domyślne źródło pokazu na żywo (`is_demo = False`, tryb `[ML] Mapa prognoz modelu Random Forest`). *Przed zajęciami warto otworzyć link 5 min wcześniej w celu wybudzenia kontenera.* |
| **2. Alternatywa lokalna (Plan B — Windows)** | `.\scripts\run_local_presentation.ps1` *(lub `streamlit run app.py`)* | Natychmiastowe uruchomienie z lokalnego dysku na `http://localhost:8501` w razie braku internetu lub awarii chmury. |
| **3. Alternatywa lokalna (Plan B — macOS/Linux)** | `./scripts/run_local_presentation.sh` | Odpowiednik skryptu awaryjnego na macOS/Linux (weryfikuje artefakty i startuje Streamlit). |
| **4. Wersja demonstracyjna UI (`MOCK`)** | Przełącznik w panelu bocznym: **`[DEMO] Próbka interfejsu (Sprint 1)`** (`data/demo/`, `is_demo = True`) | Wyraźnie oznaczona pomarańczowym banerem wersja demonstracyjna z syntetycznymi danymi ze Sprintu 1 — nigdy nie mieszana z produkcyjnymi predykcjami ani treningiem. |

---

## 2. Podział ról i przebieg wystąpienia (`Warunek #4`)

### Część I — Tomasz (`T7hom`, ~5 min): Dane, GIS, EDA, Protokół i Ocena Uczciwości
1. **Problem i źródła danych (wspomagane widokiem `[OBSERWACJE]` w aplikacji):**
   - Dlaczego jesień `2025` (`01.09 – 02.11.2025`, `518` $\rightarrow$ `513` raportów z `grzyby.pl` za zgodą autora portalu + `30` powiatów Dolnego Śląska z PRG/BDL + `2 910` rekordów Open-Meteo ERA5-Land z `31`-dniowym buforem od `01.08`).
   - Rozróżnienie `NULL` vs `0.0 szt./h` (`45` jawnych pustych koszyków vs `2` powiaty bez raportów: `0217`, `0262`) oraz unikanie pozornej dokładności (`479` punktów precyzyjnych vs `34` raporty powiatowe).
2. **Odkrycia z EDA (`docs/eda_and_lag_analysis.md` / sprawozdanie):**
   - **Obfitość raportów $\neq$ obfitość grzybów:** w weekendy jest **2,61× więcej raportów**, ale mediana wydajności jest identyczna (`15,0` vs `15,0 szt./h`, $p = 0{,}7259$).
   - **Efekt opóźnienia (*Lag Effect*):** liczba dni deszczowych w oknie 14–21 dni (`rainy_days_lag_21d`: $\rho = +0{,}368, p < 10^{-12}$) jest znacznie silniejszym sygnałem niż surowa suma milimetrów z ostatnich 7 dni ($r = -0{,}101$).
3. **Protokół czasowy i uczciwa ocena na teście (`[GRZ-13]`, `[GRZ-17]`):**
   - Sztywny podział *Out-of-Time* (`Train = 386` do `12.10`, `Test = 127` od `13.10`) i cechy *Point-in-Time* (`issued_at = t - H`).
   - Granice zaufania: na `H = 1` model bije baseline (`MAE = 14,67` vs `15,29 szt./h`, `Macro-F1 = 0,4518` vs `0,3918`), ale na `H = 2, 3` klasyfikator spada poniżej baseline'u (`0,369–0,381`), a skrajne wysypy (`100 szt./h` w pow. milickim) są zaniżane.

### Część II — Dawid (`Ahuke`, ~5 min): Pipeline ML, Mapa Prognoz i Przepływ Użytkownika na Żywo
1. **Architektura potoku ML (`[GRZ-14]`, `[GRZ-16]`):**
   - Potok `Random Forest` (`rf_pipeline_v1.0`): *Empirical Bayes Target Encoding* powiatów fitowane tylko na `Train`, wskaźniki braków `add_indicator=True` dla `12` powiatów bez taksacji BDL oraz porównanie z `GradientBoostingRegressor`.
   - Pokaz w aplikacji na żywo (`https://grzybobranie.streamlit.app/`): domyślny scenariusz **`Szczyt października (2025-10-19)`**, przełączenie na **`Wczesny październik (2025-10-05)`** + horyzont **`+2 dni`** (przeliczenie na żywo z `.joblib`), filtr gatunku **`Borowik szlachetny`**.
2. **Ranking obszarów i Panel jakości danych (`[GRZ-21]`, `[GRZ-18]`):**
   - Ustawienie punktu startowego (`Wrocław`) i promienia (`60 km`) $\rightarrow$ pokaz **Rankingu obszarów** (geodezyjna odległość Haversine do centroidu powiatu, wyraźne zastrzeżenie, że nie jest to nawigacja drogowa).
   - Otwarcie **Panelu informacji o wyniku i jakości danych** pod mapą: wyjaśnienie koloru `HEX`, okna `21d`, szacunku `szt./h` z raportów, braku lokalnej pewności statystycznej i braku obietnicy gwarantowanych zbiorów.
3. **Przypadki brzegowe i odtwarzalność (`[GRZ-20]`, `[GRZ-23]`):**
   - Wybór scenariusza **`Niepełna historia 21d (2025-08-11)`** $\rightarrow$ neutralny szary kolor `#B4B4B0`, status `NIEDOSTĘPNY (NULL)` i pozycja `—` na końcu rankingu.
   - Krótka informacja o banerze `STALE_ARCHIVE` (oznaczenie archiwum sezonu 2025) oraz zakładce **Audyt zgodności 1:1 mapy z bezpośrednim wywołaniem `.joblib`**.

---

## 3. Krótka lista odpowiedzi na pytania prowadzącego (Q&A)

- **Dlaczego dane są z jesieni 2025?** — To ostatni zamknięty, pełny sezon jesienny (9 tygodni: `01.09–02.11.2025`) z archiwum `grzyby.pl`, dobrany dla pełnej powtarzalności badań, podziału czasowego i braku ciągłego scrapingu na żywo w aplikacji.
- **Dlaczego `R²` wynosi około `0`?** — W podziale czasowym średnia testu (`24,76 szt./h`) jest wyższa niż treningu (`16,55 szt./h`), przez co metryką główną jest `MAE` (`14,67` vs `15,29` baseline) i korelacja rangowa `Spearman ρ` (`+0,366`).
- **Czy `Pewność` / `class_probabilities` to prawdopodobieństwo znalezienia grzybów?** — Nie, zarówno w aplikacji, jak i w dokumentacji jawnie wskazujemy, że jest to heurystyczny wskaźnik kompletności/dopasowania siedliska i nieskalibrowane głosy drzew.
