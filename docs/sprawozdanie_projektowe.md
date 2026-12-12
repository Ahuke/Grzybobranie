# Sprawozdanie z realizacji projektu: „Gdzie na grzyby?”

**Tytuł projektu:** _Gdzie na grzyby? Przestrzenny system predykcji wysypu grzybów w oparciu o raporty zbieraczy (`grzyby.pl`), siedliska leśne (BDL) i meteorologię (Open-Meteo)_
**Autorzy:** Tomasz Broda (`T7hom`), Dawid Leśniak (`Ahuke`)
**Obszar pilotażowy:** Województwo dolnośląskie (`TERYT 02`, 30 powiatów, powierzchnia $19\,941{,}7\text{ km}^2$)
**Okres badawczy:** `2025-09-01` – `2025-11-02` (9 tygodni sezonu jesiennego; historia pogody od `2025-08-01`)
**Status dokumentu:** Wersja końcowa v2.0 (obejmuje pełny zakres `GRZ-01`–`GRZ-24` oraz rozszerzenie produkcyjne `v2`: `hgb_multiseason_v2.1`, 638 kompleksów leśnych BDL i prognozę pogody na żywo `+7 dni`)

---

## Spis treści

1. [Streszczenie wykonawcze](#1-streszczenie-wykonawcze)
2. [Sformułowanie problemu i cele badawcze](#2-sformułowanie-problemu-i-cele-badawcze)
3. [Źródła danych i potok pozyskania (ETL)](#3-źródła-danych-i-potok-pozyskania-etl)
4. [Przetwarzanie przestrzenne i inżynieria cech _Point-in-Time_](#4-przetwarzanie-przestrzenne-i-inżynieria-cech-point-in-time)
5. [Eksploracyjna analiza danych (EDA) i efekt opóźnienia opad–zbiory](#5-eksploracyjna-analiza-danych-eda-i-efekt-opóźnienia-opadzbiory)
6. [Protokół ewaluacji, podział czasowy i modele odniesienia (Baseline)](#6-protokół-ewaluacji-podział-czasowy-i-modele-odniesienia-baseline)
7. [Modelowanie uczenia maszynowego i ewaluacja końcowa](#7-modelowanie-uczenia-maszynowego-i-ewaluacja-końcowa)
8. [Architektura aplikacji interaktywnej (Streamlit)](#8-architektura-aplikacji-interaktywnej-streamlit)
9. [Ograniczenia badania, wnioski i planowane rozszerzenia](#9-ograniczenia-badania-wnioski-i-planowane-rozszerzenia)
10. [Rozwój systemu do wersji produkcyjnej v2 (`hgb_multiseason_v2.1`)](#10-rozwój-systemu-do-wersji-produkcyjnej-v2-hgb_multiseason_v21)

---

## 1. Streszczenie wykonawcze

Celem projektu było zaprojektowanie, zbudowanie i empiryczne zweryfikowanie systemu analityczno-predykcyjnego szacującego obfitość występowania grzybów jadalnych w lasach województwa dolnośląskiego (`30` powiatów). System integruje trzy niezależne domeny danych:

1. **Dane obywatelskie (_citizen science_):** `518` raportów zbieraczy z portalu `grzyby.pl` z 9 tygodni jesieni 2025 r., z czego po rygorystycznym lejku jakościowym zakwalifikowano **`513` obserwacji treningowych** (`28 / 30` powiatów).
2. **Dane przestrzenne i siedliskowe:** granice administracyjne 30 powiatów (PRG / GUGiK), wskaźniki lesistości GUS oraz wektorowa próbka taksacyjna Banku Danych o Lasach (`N = 105` wydzieleń leśnych dla 18 powiatów).
3. **Dane meteorologiczne i glebowe:** kompletny, bezlukowy szereg czasowy `2 910` rekordów dziennych (`30` powiatów $\times$ `97` dni od `2025-08-01` do `2025-11-05`) z reanalizy ECMWF ERA5-Land (Open-Meteo).

Najważniejsze dotychczasowe wnioski z projektu:

- **Obfitość raportów nie oznacza obfitości grzybów:** liczba zgłoszeń rośnie w weekendy **2,61-krotnie** ($14{,}56$ vs $5{,}58$ raportu/dobę, test Manna-Whitneya $p = 8 \cdot 10^{-6}$), podczas gdy rzeczywista wydajność zbioru (`yield_pcs_per_h`) pozostaje statystycznie niezmienna (mediana `15,0` vs `15,0 szt./h`, $p = 0{,}7259$).
- **Efekt opóźnienia opadów (_Lag Effect_):** surowa suma opadów w krótkim oknie 7-dniowym nie wyjaśnia wysypu (wykazuje wręcz słabą ujemną korelację $r = -0{,}101$). Istotny, silny sygnał dodatni pojawia się dopiero dla **częstości dni deszczowych ($\ge 1{,}0\text{ mm/dobę}$) w dłuższym oknie**: `rainy_days_lag_14d_count` ($r = +0{,}262, \rho = +0{,}300, p < 10^{-8}$) oraz okno 21-dniowe (`rainy_days_lag_21d`: $r = +0{,}337, \rho = +0{,}368, p < 10^{-12}$).
- **Brak fałszywej precyzji i wycieku czasowego:** `34` raporty o dokładności powiatowej nie są sztucznie przypisywane do pojedynczych wydzieleń leśnych, a wszystkie cechy pogodowe w tabeli analitycznej (`70` kolumn) oraz w module predykcji wyliczane są ściśle do doby odcięcia `feature_cutoff_date = issued_at` ($t - H$).

---

## 2. Sformułowanie problemu i cele badawcze

### 2.1. Kontekst i motywacja

Wysyp owocników grzybów kapeluszowych jest procesem biologicznym silnie zależnym od historii wilgotności ściółki i gleby w poprzedzających 1–3 tygodniach, temperatury powietrza i gleby (w tym występowania przymrozków) oraz składu gatunkowego drzewostanu (mikoryza z sosną, dębem, bukiem lub świerkiem). Istniejące portale grzybiarskie prezentują wyłącznie surowe relacje _post factum_, często obarczone silnym błędem selekcji (koncentracja aktywności zbieraczy w weekendy oraz w najpopularniejszych kompleksach leśnych).

### 2.2. Formalna definicja zadania predykcyjnego

Na podstawie audytu danych (`[GRZ-06]`, [`docs/data_audit.md`](data_audit.md)) przyjęto dla pojedynczej pary _(powiat `region_id`, data docelowa `target_date`)_ dwupostaciowy cel predykcji:

1. **Zadanie regresji (główne):** prognoza ciągłej wydajności zbioru **`yield_pcs_per_h`** wyrażonej w **`[szt./h]`** na jednego zbieracza (wartość $\ge 0{,}0$).
2. **Zadanie klasyfikacji 3-klasowej (pomocnicze dla mapy UI):** prognoza kategorii obfitości **`abundance_class`**:
   - **`BRAK`**: $< 5{,}0\text{ szt./h}$ (`112` raportów, `21,83%` w zbiorze),
   - **`SREDNIO`**: $5{,}0\text{–}20{,}0\text{ szt./h}$ (`239` raportów, `46,59%`),
   - **`WYSYP`**: $> 20{,}0\text{ szt./h}$ (`162` raporty, `31,58%`).

**Fundamentalna reguła kontraktu danych (`NULL` vs `0.0`):**
Brak raportu w danym powiecie i dniu oznacza **brak obserwacji (`NULL`)**, nigdy zerowy zbiór. Wartość `0.0 szt./h` występuje wyłącznie wtedy, gdy zbieracz potwierdził wyjście do lasu i pusty koszyk (`45` jawnych raportów zerowych w zbiorze, tj. `8,77%`).

---

## 3. Źródła danych i potok pozyskania (ETL)

Wszystkie zbiory źródłowe zostały ustandaryzowane, zweryfikowane automatycznymi testami jednostkowymi i powiązane wspólnym kluczem przestrzennym **`region_id`** (4-znakowy kod TERYT powiatu, `"0201"`–`"0265"`).

| Źródło danych                                     | Zakres i rozdzielczość                                                    | Skrypt odtwarzający                 | Artefakt wynikowy                                                                    | Jakość i kompletność                                                                                                                |
| ------------------------------------------------- | ------------------------------------------------------------------------- | ----------------------------------- | ------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------- |
| **Portal `grzyby.pl`** (`[GRZ-03]`, `[GRZ-07]`)   | 9 tygodniowych zrzutów (`2025-09-01` – `2025-11-02`), woj. dolnośląskie   | `scripts/build_reports_dataset.py`  | `data/processed/reports.parquet` (`518`), `reports.csv` (`513`)                      | `518` surowych $\rightarrow$ `513` ważnych treningowych (`5` wykluczono: `4` parki miejskie / brak lasu, `1` anomalia `250 szt./h`) |
| **GUGiK PRG, GUS, BDL** (`[GRZ-05]`, `[GRZ-08]`)  | Granice `30` powiatów + próbka `105` wydzieleń BDL                        | `scripts/build_spatial_features.py` | `areas.geojson`, `forest_features.parquet` (`30`), `reports_spatial.parquet` (`518`) | `0` nieprzypisanych raportów; mnożnik łączenia = `1,0000`; `18/30` powiatów z profilem taksacyjnym BDL, `30/30` z lesistością GUS   |
| **Open-Meteo ERA5-Land** (`[GRZ-04]`, `[GRZ-09]`) | Siatka dzienna dla centroidów `30` powiatów (`2025-08-01` – `2025-11-05`) | `scripts/fetch_pilot_weather.py`    | `data/processed/weather_daily.parquet` (`2 910` wierszy)                             | `0` brakujących dni (`100%` kompletności); `31` dni bufora przed `2025-09-01`; jawny cache offline                                  |

---

## 4. Przetwarzanie przestrzenne i inżynieria cech _Point-in-Time_

### 4.1. Unikanie pozornej dokładności przestrzennej (`[GRZ-08]`)

Na portalu `grzyby.pl` część zgłoszeń wskazuje konkretną miejscowość (`484` raporty sklasyfikowane jako `point_precise`, w tym `479` ważnych treningowo), natomiast część podaje wyłącznie nazwę powiatu (`34` raporty `county_aggregate`). W projekcie rozwiązano problem pozornej dokładności (_False Precision_):

- Raporty powiatowe mają flagę `point_represents_specific_forest = False` i łączone są z cechami zagregowanymi całego powiatu po `region_id`, bez losowego przypisywania do konkretnego oddziału leśnego.
- Wszystkie obliczenia powierzchni (ha, $\text{km}^2$) i odległości do centroidu powiatu wykonywano w układzie metrycznym **`EPSG:2180`** (PUWG 1992), a warstwy wizualizacyjne zapisano w **`EPSG:4326`**.
- Łączenie tabel zachowało ścisłą relację **1:1** (`multiplication_factor = 1.0000`).

### 4.2. Cechy _Point-in-Time_ i wejście do prognoz (`[GRZ-10]`, `[GRZ-15]`)

W module `src/features.py` zbudowano tabelę analityczną [`data/processed/features.parquet`](../data/processed/features.parquet) (`513` wierszy $\times$ `70` kolumn) przy ścisłym rozdzieleniu:

- `observation_date` / `target_date` ($t$) – data grzybobrania / dzień prognozowany,
- `issued_at` ($t_0 = t - H$) – data wystawienia prognozy,
- `feature_cutoff_date` ($t_{\text{cutoff}} = t_0$) – granica dostępności danych pogodowych.

Wszystkie okna opadowe i temperaturowe o długości $k \in \{3, 7, 14, 21\}$ dni obejmują wyłącznie domknięty przedział $[t_{\text{cutoff}} - (k - 1),\; t_{\text{cutoff}}]$. Dla horyzontu bazowego $H = 1$ dzień okno 7-dniowe wynosi $[t - 7,\; t - 1]$ i **nigdy nie korzysta z pogody z dnia zbioru $t$**.

W ramach zadania `[GRZ-15]` (`src/inference_features.py`, `scripts/build_prediction_inputs.py`) przygotowano wspólny generator cech wejściowych do prognoz dla wybranych obszarów i horyzontów $H \in \{1, 2, 3\}$ dni, który:

- gwarantuje 100% zgodności nazw, jednostek i typów **42 cech modelowych** ze słownikiem treningowym `FEATURE_DICTIONARY`,
- w symulacji historycznej generuje identyczny wektor cech nawet po usunięciu całej pogody dla `date > issued_at`,
- zachowuje `NULL` (nigdy `0.0`) dla brakującej historii pogodowej (`PARTIAL_HISTORY`) oraz powiatów bez profilu taksacyjnego BDL (`COMPLETE_WEATHER_NO_BDL_STAND`), a obszary spoza Dolnego Śląska jawnie blokuje lub oznacza jako `OUT_OF_COVERAGE`.

---

## 5. Eksploracyjna analiza danych (EDA) i efekt opóźnienia opad–zbiory

Pełna analiza została przeprowadzona w skrypcie `scripts/run_eda_and_lag_analysis.py` oraz notebooku `notebooks/01_eda_lag_effect.ipynb` na zwalidowanej próbie **`n = 513` obserwacji** (`[GRZ-11]`, [`docs/eda_and_lag_analysis.md`](eda_and_lag_analysis.md)).

### 5.1. Rozkład wydajności zbioru i pokrycie przestrzenne

![Rozkład wydajności grzybobrania oraz koncentracja przestrzenna raportów (n = 513)](figures/eda_01_yield_and_reports_distribution.png)
_Rys. 1. Rozkład zmiennej docelowej `yield_pcs_per_h` oraz rozkład przestrzenny `n = 513` zwalidowanych raportów w 28 aktywnych powiatach woj. dolnośląskiego (Gini = 0,5443 dla 30 powiatów; `0217` strzeliński i `0262` m. Legnica bez raportów)._

Średnia wydajność w próbie `n = 513` wynosi **`18,59 szt./h`** ($\text{SD} = 18{,}00$), mediana **`15,0 szt./h`** ($\text{IQR} = [5{,}0;\; 30{,}0]\text{ szt./h}$, zakres `0,0–120,0 szt./h`, skośność `1,869`). Najwyższą aktywność odnotowano w dużych kompleksach leśnych: pow. bolesławiecki `0201` (`101` raportów, `19,69%`), oleśnicki `0214` (`59`) i milicki `0213` (`58`).

### 5.2. Oddzielenie obfitości raportów od obfitości grzybów

![Sezonowość tygodniowa oraz porównanie dni roboczych i weekendów (n = 513 raportów, N = 63 dni)](figures/eda_02_seasonality_and_volume_vs_yield.png)
_Rys. 2. Porównanie dziennej liczby zgłoszeń oraz wydajności zbioru (`yield_pcs_per_h`) w dni robocze (`N = 45` dni, `n = 251` raportów) i weekendy (`N = 18` dni, `n = 262` raporty)._

W analizie danych obywatelskich potwierdzono empirycznie kluczowe rozróżnienie:

- **Obfitość raportów (liczba zgłoszeń/dobę):** rośnie w weekendy **2,61-krotnie** (`14,56` vs `5,58` raportu/dobę, $U = 698{,}0$, $p = 8{,}0 \cdot 10^{-6}$).
- **Obfitość grzybów (`yield_pcs_per_h`):** brak istotnej różnicy między dniami roboczymi a weekendami (mediana identyczna: `15,0` vs `15,0 szt./h`, średnia `18,07` vs `19,08 szt./h`, $U = 33\,468{,}0$, $p = 0{,}7259$). Wolumen zgłoszeń odzwierciedla zatem czas wolny zbieraczy, a nie zagęszczenie grzybów w lesie.

### 5.3. Efekt opóźnienia opadów (_Lag Effect_ 1–21 dni)

![Porównanie okien opadów i dni deszczowych przed zbiorem (n = 513)](figures/eda_03_precipitation_lag_comparison.png)
_Rys. 3. Związek okien opadów oraz liczby dni deszczowych ($\ge 1\text{ mm/dobę}$) z wydajnością i klasami obfitości zbioru (`BRAK`: $n=112$, `SREDNIO`: $n=239$, `WYSYP`: $n=162$) dla próby `n = 513`._

Zestawienie najważniejszych korelacji z wydajnością `yield_pcs_per_h` (`n = 513`, dla `pine_share_pct` `n = 433`):

| Cecha (`features.parquet`)    | Opis                                 |         Pearson $r$ ($p$) |     Spearman $\rho$ ($p$) | Kruskal-Wallis $H$ ($p$) |
| ----------------------------- | ------------------------------------ | ------------------------: | ------------------------: | -----------------------: |
| `precip_cutoff_1d_mm`         | Opad w dobie $t-1$ `[mm]`            |        `-0,088` (`0,046`) |        `-0,048` (`0,275`) |         `5,40` (`0,067`) |
| `precip_lag_7d_mm`            | Suma opadów 7d `[mm]`                |        `-0,101` (`0,022`) |        `-0,131` (`0,003`) |     `30,70` (`< 0,0001`) |
| `precip_lag_14d_mm`           | Suma opadów 14d `[mm]`               |        `-0,005` (`0,916`) |        `-0,009` (`0,845`) |     `29,69` (`< 0,0001`) |
| `precip_slice_15_21d_mm`      | Opad w 3. tyg. `[t-21..t-15]` `[mm]` |        `+0,087` (`0,049`) |  **`+0,180`** (`0,00004`) |     `33,25` (`< 0,0001`) |
| `rainy_days_lag_7d_count`     | Dni z opadem $\ge 1\text{ mm}$ w 7d  |       `+0,150` (`0,0007`) |       `+0,145` (`0,0010`) |       `13,40` (`0,0012`) |
| `rainy_days_lag_14d_count`    | Dni z opadem $\ge 1\text{ mm}$ w 14d | **`+0,262`** (`< 0,0001`) | **`+0,300`** (`< 0,0001`) |     `38,28` (`< 0,0001`) |
| `rainy_days_lag_21d` _(k=21)_ | Dni z opadem $\ge 1\text{ mm}$ w 21d | **`+0,337`** (`< 0,0001`) | **`+0,368`** (`< 0,0001`) |     `52,14` (`< 0,0001`) |
| `forest_cover_pct`            | Lesistość powiatu BDL `[%]`          | **`+0,197`** (`< 0,0001`) | **`+0,222`** (`< 0,0001`) |       `17,14` (`0,0002`) |
| `pine_share_pct` (`n=433`)    | Udział sosny wg BDL `[%]`            |   **`+0,161`** (`0,0008`) | **`+0,241`** (`< 0,0001`) |     `30,07` (`< 0,0001`) |

**Wniosek kluczowy:** Dla owocnikowania grzybów znacznie ważniejsza od gwałtownych sum milimetrów jest **regularność opadów w oknie 14–21 dni** (utrzymanie wilgotności ściółki), natomiast deszcz bezpośrednio przed dniem zbioru (`t-1`) koreluje ujemnie z raportowanym zbiorem. Test wrażliwości wykazał, że wykluczenie Top-1, Top-3, a nawet Top-5 najliczniejszych powiatów nie zmienia znaku ani istotności zależności dla `rainy_days_lag_14d_count` ($r = +0,265, \rho = +0,314, p = 4{,}2 \cdot 10^{-5}$).

---

## 6. Protokół ewaluacji, podział czasowy i modele odniesienia (Baseline)

Aby uniknąć przecieku czasowego z przyszłości oraz dzielenia raportów z tych samych wycieczek między zbiory, w `[GRZ-13]` (`src/evaluation.py`, `src/baseline.py`, [`docs/evaluation_protocol.md`](evaluation_protocol.md)) ustalono stały **podział czasowy (Temporal Split / Out-of-Time)** dla `513` ważnych obserwacji:

| Podzbiór               | Zakres dat                             | Liczba raportów |   Udział | Pokryte powiaty | Średnia / Mediana `yield_pcs_per_h` | Rozkład `BRAK / SREDNIO / WYSYP`                   |
| ---------------------- | -------------------------------------- | --------------: | -------: | --------------: | ----------------------------------: | -------------------------------------------------- |
| **Treningowy (Train)** | `2025-09-01` – `2025-10-12` (Tyg. 1–6) |       **`386`** | `75,24%` |       `27 / 30` |            `16,55` / `13,50 szt./h` | `97` (`25,1%`) / `182` (`47,2%`) / `107` (`27,7%`) |
| **Testowy (Test)**     | `2025-10-13` – `2025-11-02` (Tyg. 7–9) |       **`127`** | `24,76%` |       `21 / 30` |            `24,76` / `20,00 szt./h` | `15` (`11,8%`) / `57` (`44,9%`) / `55` (`43,3%`)   |

_(Dodatkowo zdefiniowano podział 3-częściowy do strojenia hiperparametrów: Train `N = 333` do `2025-10-05`, Val `N = 111` `2025-10-07..10-19`, Test `N = 69` `2025-10-20..11-02`)._

### Wyniki modeli bazowych na zbiorze testowym ($N = 127$, dopasowanie wyłącznie na `Train`)

| Zadanie          | Model odniesienia              | MAE `[szt./h]` | RMSE `[szt./h]` | Spearman $\rho$ |     $R^2$ |     Macro-F1 | Weighted-F1 |
| ---------------- | ------------------------------ | -------------: | --------------: | --------------: | --------: | -----------: | ----------: |
| **Regresja**     | Global Mean (`16,55 szt./h`)   |   **`15,726`** |        `23,746` |        `0,0000` | `-0,1356` |            — |           — |
| **Regresja**     | Global Median (`13,50 szt./h`) |       `16,433` |        `24,966` |        `0,0000` | `-0,2553` |            — |           — |
| **Regresja**     | Powiat Historical Mean         |   **`15,286`** |        `23,348` |        `0,3156` | `-0,0979` |            — |           — |
| **Klasyfikacja** | Majority Class (`SREDNIO`)     |              — |               — |               — |         — | **`0,2065`** |    `0,2781` |
| **Klasyfikacja** | Powiat Historical Majority     |              — |               — |               — |         — | **`0,3918`** |    `0,3884` |
| **Klasyfikacja** | Stratified Random (`seed=42`)  |              — |               — |               — |         — |     `0,3512` |    `0,3927` |

> **Uwaga dotycząca $R^2$:** W teście poza czasem średnia zbioru testowego (`24,76 szt./h`) różni się od średniej treningowej (`16,55 szt./h`), przez co stałe predyktory treningowe osiągają ujemne $R^2$. Główną metryką regresji jest więc **MAE** oraz korelacja rangowa **Spearmana**, a główną metryką klasyfikacji **Macro-F1** (ponieważ _Majority Class_ ma `0,0` Recall dla klas `BRAK` i `WYSYP`).

**Ustalony cel oceny dla modeli ML (`[GRZ-14]` i `[GRZ-17]`):**

- Regresja: testowe **MAE $< 14,5\text{ szt./h}$** oraz **Spearman $\rho > 0{,}20$** (bez obietnicy, że ML musi bezwarunkowo pokonać baseline).
- Klasyfikacja: testowe **Macro-F1 $> 0{,}45$** przy niezerowym _Recall_ dla wszystkich 3 klas.

---

## 7. Modelowanie uczenia maszynowego i ewaluacja końcowa

### 7.1. Architektura kompletnego potoku (`[GRZ-14]`, `rf_pipeline_v1.0`)
W module `src/model_pipeline.py` (skrypt `scripts/train_model.py`) wytrenowano i zapisano dwa samowystarczalne potoki `sklearn.pipeline.Pipeline` (`models/rf_yield_pipeline.joblib` dla regresji oraz `models/rf_abundance_pipeline.joblib` dla klasyfikacji), dopasowywane **wyłącznie na zbiorze treningowym (`Train`, $N = 386$)** bez jakiegokolwiek dostrajania do zbioru testowego (`retuned_on_test = False`):

1. **`DomainFeatureProcessor`:** blokuje rekordy demonstracyjne (`is_demo == True`) i kolumny post-hoc, wylicza wygładzone statystyki powiatowe (*Empirical Bayes Target Encoding*, `smoothing = 1.0`, z bezpiecznym fallbackiem dla powiatów nieobecnych w treningu: `0217`, `0262`) oraz cechy różnicowe 2. i 3. tygodnia opadów (`precip_slice_8_14d_mm`, `precip_slice_15_21d_mm`, `forest_x_precip_21d`).
2. **`ColumnTransformer`:** dla cech liczbowych stosuje `SimpleImputer(strategy="median", add_indicator=True)`, dzięki czemu `80` rekordów z powiatów bez profilu taksacyjnego BDL otrzymuje jawne flagi braków (`missingindicator_*`) i **nigdy nie jest mylonych z lasem o `0,0%` udziale sosny czy dębu**; cechy kategoryczne koduje przez `OneHotEncoder(handle_unknown="ignore")`.
3. **Estymatory końcowe:** `RandomForestRegressor(n_estimators=200, max_depth=5, min_samples_leaf=2, max_features=0.6)` oraz `RandomForestClassifier(n_estimators=100, max_depth=4, class_weight=...)`.

### 7.2. Wyniki modelu na odłożonym zbiorze testowym ($N = 127$, `2025-10-13` – `2025-11-02`)

| Zadanie | Model | MAE `[szt./h]` | RMSE `[szt./h]` | Spearman $\rho$ | Macro-F1 | Weighted-F1 |
|---|---|---:|---:|---:|---:|---:|
| **Regresja** | **RandomForestRegressor (`rf_yield_pipeline`)** | **`14,669`** | **`22,292`** | **`+0,3662`** | — | — |
| **Regresja** | GradientBoostingRegressor (porównawczy) | `14,793` | `22,536` | `+0,3500` | — | — |
| **Regresja** | _Baseline: Powiat Historical Mean_ | _`15,286`_ | _`23,348`_ | _`+0,3156`_ | — | — |
| **Regresja** | _Baseline: Global Mean (`16,55 szt./h`)_ | _`15,726`_ | _`23,746`_ | _`0,0000`_ | — | — |
| **Klasyfikacja** | **RandomForestClassifier (`rf_abundance_pipeline`)** | — | — | — | **`0,4518`** | **`0,4655`** |
| **Klasyfikacja** | _Baseline: Powiat Historical Majority_ | — | — | — | _`0,3918`_ | _`0,3884`_ |
| **Klasyfikacja** | _Baseline: Majority Class (`SREDNIO`)_ | — | — | — | _`0,2065`_ | _`0,2781`_ |

- **Wkład cech (Top Feature Importances):** najwyższą ważność w regresorze uzyskały zmienne pogodowo-glebowe (`wind_speed_mean_7d_kmh`, `precip_slice_15_21d_mm`, `precip_lag_14d_mm`, `temp_min_lag_3d_c`, `temp_min_night_c`, `soil_temperature_0_7cm_c`) w połączeniu z wygładzoną historią powiatu (`county_hist_mean_smoothed`, `county_hist_wysyp_rate`).

### 7.3. Analiza błędów po horyzontach, klasach i regionach (`[GRZ-17]`)

Szczegółowa ewaluacja zapisana w [`docs/model_evaluation_and_errors.md`](model_evaluation_and_errors.md) i [`data/processed/heldout_error_analysis.json`](../data/processed/heldout_error_analysis.json) ujawniła kluczowe granice zaufania do modelu:

1. **Degradacja wzdłuż horyzontu ($H = 1, 2, 3$ dni, wejście Point-in-Time z `[GRZ-15]`):**
   - **`H = 1` dzień:** MAE = **`14,669`**, Spearman = **`+0,3662`**, Macro-F1 = **`0,4518`** (pokonuje wszystkie baseline'y).
   - **`H = 2` dni:** MAE = `14,707`, Spearman = `+0,3567`, Macro-F1 = **`0,3686`** *(spada poniżej baseline'u powiatowego `0,3918`)*.
   - **`H = 3` dni:** MAE = `15,161`, Spearman = `+0,2993`, Macro-F1 = **`0,3809`** *(spada poniżej baseline'u powiatowego `0,3918`)*.
   - *Wniosek:* klasyfikator był trenowany na odcięciu $H=1$ i **poprawia baseline wyłącznie dla prognozy na kolejny dzień ($H=1$)**.
2. **Kompresja wariancji według klas (`BRAK / SREDNIO / WYSYP`):**
   - Model jest najdokładniejszy w środkowej klasie **`SREDNIO`** ($N = 57$, **MAE = `6,19 szt./h`**).
   - Dla klasy **`BRAK`** ($N = 15$) MAE wynosi `12,37 szt./h` (lekkie zawyżanie), a dla skrajnych wysypów **`WYSYP`** ($N = 55$) MAE rośnie do **`24,08 szt./h`** — drzewa o głębokości `5` zaniżają ekstremalne zgłoszenia `100,0 szt./h` (m.in. w `0213 powiat milicki`, $N = 25$, `MAE = 27,21 szt./h`) do przedziału `18–22 szt./h`.
3. **Pokrycie regionalne i hipoteza fali wysypu:**
   - W okresie testowym wystąpiło **`21 / 30` powiatów**, a **`9` powiatów** nie miało ani jednej obserwacji testowej. Ze względu na braki czasowo-przestrzenne w `9` powiatach oraz koncentrację `42,50%` danych w 3 powiatach, **pokrycie danych z jednego sezonu nie pozwala na wiarygodne potwierdzenie ani odrzucenie hipotezy o przestrzennym przemieszczaniu się fali wysypu**.
4. **Kalibracja i niepewność:**
   - Surowy wynik regresji (`predicted_yield_pcs_per_h`), heurystyczny wskaźnik `confidence_score` (`0,0–1,0`) oraz głosy drzew klasyfikatora **nie stanowią skalibrowanego prawdopodobieństwa** zdarzenia.

---

## 8. Architektura aplikacji interaktywnej (Streamlit)

Aplikacja uruchomiona w `app.py` (moduły `src/data_loader.py`, `src/prediction_service.py`, `src/geo_utils.py`, `src/ranking.py`, `src/refresh_pipeline.py`, `src/deployment_check.py`, `src/config.py`) realizuje interaktywny pulpit przestrzenny oparty na PyDeck i kontrakcie danych (`docs/data_contract.md`).

### Funkcjonalności zrealizowane (`[GRZ-02]`, `[GRZ-05]`, `[GRZ-12]`, `[GRZ-16]`–`[GRZ-21]`, `[GRZ-23]`):

- **Mapa prognoz ML i integracja potoku (`[GRZ-16]`):** zintegrowano generator wejścia Point-in-Time (`[GRZ-15]`) z zapisanymi potokami `.joblib` (`[GRZ-14]`). Aplikacja obsługuje **`4 500` prekomputowanych prognoz** (`data/processed/predictions.csv`, `2025-10-13` – `2025-11-06`, `H = 1`) oraz przeliczanie na żywo dla horyzontów `H = 1..3` dni.
- **Ścisłe rozdzielenie źródeł i skala `szt./h`:** wyraźne rozróżnienie etykiet `[WYNIK ML]`, `[WYNIK REGUŁOWY]`, `[OBSERWACJE TERENOWE]` i `[DANE DEMONSTRACYJNE (MOCK)]`; obszary o niepełnej historii otrzymują status `NIEDOSTEPNY` (`NULL`) zamiast sztucznej predykcji.
- **Tryb rzeczywistych obserwacji (`N = 513`, `is_demo = False`, `[GRZ-12]`):** mapa 30 powiatów z kolorowaniem według wydajności lub pokrycia raportami, obsługą `BRAK DANYCH` (`0217`, `0262`), warstwą wyłącznie `479` precyzyjnych lokalizacji (`point_precise`) oraz inspekcją 1:1 rekordów źródłowych.
- **Uczciwa komunikacja ograniczeń i panel jakości danych (`[GRZ-17]`, `[GRZ-18]`):** panel [`docs/result_and_data_quality_panel.md`](result_and_data_quality_panel.md) wyjaśnia znaczenie koloru poligonu, datę danych i prognozy, pokrycie wybranego powiatu raportami, spadek klasyfikatora poniżej baseline'u dla `H = 2–3` dni, nieskalibrowany charakter wskaźnika `Pewność` oraz obsługę niewspieranego gatunku (bez deklarowania lokalnej pewności statystycznej i bez obiecywania gwarantowanych zbiorów).
- **Ranking obszarów w zadanym promieniu (`[GRZ-21]`):** moduł `src/ranking.py` ([`docs/area_ranking.md`](area_ranking.md)) szereguje powiaty w promieniu Haversine (`EPSG:4326`) od wybranego punktu odniesienia (centroid powiatu, z jawnym zastrzeżeniem braku nawigacji drogowej) i zawsze spycha obszary bez danych (`NIEDOSTEPNY`) na koniec rankingu.
- **Bezpieczne odświeżanie danych i oznaczanie starych wyników (`[GRZ-20]`):** moduł `src/refresh_pipeline.py` ([`docs/refresh_procedure.md`](refresh_procedure.md)) zapewnia atomowy zapis przez plik tymczasowy (ochrona przed nadpisaniem przy błędzie), manifest `data/processed/refresh_manifest.json` oraz jawny baner ostrzegawczy `STALE_ARCHIVE` w `app.py`, gdy wyświetlane wyniki pochodzą z archiwum sezonu 2025.
- **Wdrożenie w chmurze i plan awaryjny (`[GRZ-19]`):** aplikacja została wdrożona i przetestowana po restarcie na Streamlit Community Cloud pod publicznym adresem **`https://grzybobranie.streamlit.app/`** (Python `3.12`, konfiguracja `.streamlit/config.toml`, `src/deployment_check.py`, [`docs/deployment_and_runbook.md`](deployment_and_runbook.md) oraz lokalny skrypt awaryjny `scripts/run_local_presentation.ps1`).
- **Weryfikacja E2E przepływu użytkownika (`[GRZ-23]`):** przetestowano `10/10` scenariuszy użytkownika (`S01–S10`) lokalnie i na instancji chmurowej (`scripts/verify_user_flow_grz23.py`, [`docs/e2e_user_flow_verification.md`](e2e_user_flow_verification.md), `data/processed/e2e_scenarios_report.json`), dodano obsługę pustego filtra przestrzennego, automatyczny fallback na `LIVE_PIPELINE` przy braku `predictions.csv` oraz wbudowany w UI 4-krokowy przewodnik demonstracji (`24/24` testy jednostkowe przechodzą pomyślnie).

### Funkcjonalności domknięte w ramach zamknięcia projektu (`[GRZ-24]`):

- `[x]` Zweryfikowano odtworzenie potoku, uzupełniono `README.md` (w tym ograniczenia udostępniania `data/raw/` i `.env`) oraz przygotowano wspólny scenariusz demonstracji [`docs/demo_presentation_scenario.md`](demo_presentation_scenario.md) i alternatywy lokalne (`scripts/run_local_presentation.ps1`, `scripts/run_local_presentation.sh`).

---

## 9. Ograniczenia badania, wnioski i planowane rozszerzenia

### 9.1. Zidentyfikowane ograniczenia

1. **Błąd selekcji (_selection bias_) i nierównomierne pokrycie przestrzenne:** w próbie MVP z jesieni 2025 `42,50%` obserwacji pochodzi z 3 powiatów (`0201`, `0214`, `0213`), a 2 powiaty (`0217`, `0262`) nie miały ani jednego raportu.
2. **Szum pomiarowy etykiety i brak pojedynczych gatunków w jednym sezonie:** wartości `szt./h` są szacowane przez zbieraczy (częste zaokrąglenia do `10, 15, 20, 30`), a w próbie jesieni 2025 **`55,17%` (`283 / 513`)** wpisów to kosze mieszane lub brak deklaracji gatunku (`NULL`) — problem ten rozwiązano w wersji `v2` poprzez rozszerzenie zbioru o lata `2022–2025` (`3 523` unikalne obserwacje).
3. **Przybliżenie punktowe pogody i niepełne pokrycie taksacyjne BDL:** pogoda ERA5-Land reprezentuje siatkę ~9 km (`0.1°`), a w wariancie `v1` szczegółowy skład gatunkowy drzewostanu BDL dostępny był w próbce dla `18 / 30` powiatów (`80` z `513` raportów miało `NULL` w cechach gatunkowych BDL); w wariancie `v2` zastąpiono go warstwą **638 fizycznych kompleksów leśnych BDL**.
4. **Korelacja obserwacyjna vs przyczynowość:** w danych obserwacyjnych zmienne pogodowe współwystępują z naturalnym cyklem fenologicznym (przejście lato–jesień–zima).

### 9.2. Oddzielenie wykonanych funkcji od planowanych rozszerzeń (Post-MVP)

| Zrealizowane w projekcie (`MVP v1` + rozszerzenie `v2`) | Planowane rozszerzenia (Post-MVP) |
| --- | --- |
| Automatyczny ETL raportów `grzyby.pl` (`2022–2025`), pogody Open-Meteo (archiwum + live `+7 dni`) i warstw BDL (`638` kompleksów leśnych) | Cykliczne automatyczne odświeżanie i przyrostowe pobieranie prognoz pogody |
| Predykcja w skali 30 powiatów (`v1`) oraz 638 fizycznych kompleksów leśnych BDL (`v2`) z bezpośrednią pinezką Google Maps | Czas dojazdu drogowego (OSRM / routing) i dane radarowe IMGW w siatce 1 km |
| Odległość w linii prostej (Haversine) do centroidu oraz geolokalizacja GPS (`src/location_service.py`) | System kont użytkowników i dodawanie nowych obserwacji bezpośrednio w aplikacji |
| Model ogólny `v1` + wielosezonowy model monotoniczny `v2` (`hgb_multiseason_v2.1`) oraz 5 klasyfikatorów gatunkowych (`ROC-AUC 0,63–0,74`) | Dalsze doszkalanie na kolejnych sezonach po 2025 r. i kalibracja niepewności |

---

## 10. Rozwój systemu do wersji produkcyjnej v2 (`hgb_multiseason_v2.1`)

Po zamknięciu zakresu MVP (`v1`) system został rozbudowany na gałęzi `main` do wersji **`v2`** (`app.py`, podczas gdy klasyczny dashboard audytowy zachowano w `app_v1_classic.py`), usuwając główne ograniczenia zidentyfikowane w trakcie prac nad MVP:

| Obszar | Wersja MVP (`v1`) | Wersja produkcyjna (`v2`) |
|---|---|---|
| **Punkt wyjścia użytkownika** | Ręczny wybór powiatu/daty w panelu bocznym | Pasek lokalizacji u góry (`src/location_service.py`): miejscowość/wieś/powiat lub **Użyj mojego GPS** |
| **Horyzont czasu i pogoda** | Wyłącznie archiwum jesień 2025 (`predictions.csv`) | Pogoda na żywo + prognoza **+7 dni** z Open-Meteo (`src/live_weather.py`): klikalna oś **Dziś .. +7 dni** + tryb *Archiwum zbiorów* |
| **Dokładność na mapie** | 30 dużych poligonów powiatów | **638 fizycznych kompleksów leśnych BDL** (`src/forest_grid_service.py`, miasta/pola wycięte) + pinezka Google Maps |
| **Rekomendacja gatunków** | Ręczny mnożnik siedliskowy wagi powiatu | **5 osobnych klasyfikatorów ML gatunków** (`models/species_pipeline_v2.joblib`) z fenologią, wysokością n.p.m. i składem BDL |
| **Interfejs (`UI/UX`)** | Rozbudowany dashboard akademicki | Układ `1 → 2 → 3`: lokalizacja → oś `+7 dni` → 3 karty odpowiedzi (*Werdykt*, *Najlepszy las + weekend*, *5 gatunków*) → mapa lasów |

### 10.1. Wielosezonowy zbiór `2022–2025` i model monotoniczny `hgb_multiseason_v2.1`
- **Rozszerzone dane treningowe (`scripts/fetch_grzyby_multiseason.py`, `scripts/align_multiseason_weather.py`):** zebrano **`3 523` unikalnych obserwacji** z lat `2022–2025` (`3 900` rekordów treningowych wraz z `54` kotwicami poza sezonem i suszą; wagi czasowe sezonów: `2022: 0.5`, `2023: 0.95`, `2024: 0.85`, `2025: 1.8`).
- **Architektura z więzami monotonicznymi (`src/model_v2.py`, `scripts/train_model_v2.py`):** `V2DomainFeatureProcessor` + `TransformedTargetRegressor(log1p/expm1)` oparty na `HistGradientBoostingRegressor(loss='absolute_error')` z jawnymi więzami monotonicznymi `monotonic_cst` (`+1` dla opadów `14–21d`, wilgotności gleby i lesistości; `-1` dla liczby nocy z przymrozkiem `frost_nights_lag_7d_count`).
- **Weryfikacja zachowania fizycznego (*sanity checks*, `models/model_v2_metadata.json`):**
  - jesień sucha: **`1,38 szt./h`**, jesień mokra: **`21,31 szt./h`**, mróz zimowy: **`0,22 szt./h`** (`monotonic_wet_ge_dry = True`).
- **Wyniki walidacji czasowej i wielosezonowej:**
  - *Leave-2025-Out* (trening `2022–2024`, $N = 2\,910$ $\rightarrow$ test cały rok `2025`, $N = 775$): **MAE = `12,196 szt./h`**, **RMSE = `17,184 szt./h`**, **Spearman $\rho = +0,4908$**, $R^2 = +0,0262$.
  - Odłożony test jesień 2025 (poziom lasu BDL, $N = 138$): **MAE = `14,858 szt./h`**, **RMSE = `20,968 szt./h`** (poprawa względem `22,293` w `v1`), **Spearman $\rho = +0,3197$**, dodatnie **$R^2 = +0,0771$**.
- **Skuteczność 5 klasyfikatorów gatunkowych (`ROC-AUC` na teście roku 2025):**
  - `podgrzybek_brunatny`: **`0,7368`** (`n=393`), `borowik_szlachetny`: **`0,6831`** (`n=309`), `kania`: **`0,6829`** (`n=96`), `kurka`: **`0,6479`** (`n=96`), `maslak_zwyczajny`: **`0,6255`** (`n=167`).
