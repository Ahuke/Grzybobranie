# Sprawozdanie z realizacji projektu: „Gdzie na grzyby?”

**Tytuł projektu:** _Gdzie na grzyby? Przestrzenny system predykcji wysypu grzybów w oparciu o raporty zbieraczy (`grzyby.pl`), siedliska leśne (BDL) i meteorologię (Open-Meteo)_
**Autorzy:** Tomasz Broda (`T7hom`), Dawid Leśniak (`Ahuke`)
**Obszar pilotażowy:** Województwo dolnośląskie (`TERYT 02`, 30 powiatów, powierzchnia $19\,941{,}7\text{ km}^2$ w układzie `EPSG:2180`)
**Okres badawczy:** `2025-09-01` – `2025-11-02` (9 tygodni sezonu jesiennego; historia pogody od `2025-08-01`)
**Status dokumentu:** Wersja końcowa v2.0 (obejmuje pełny zakres `GRZ-01`–`GRZ-24` oraz rozszerzenie produkcyjne `v2`: `hgb_multiseason_v2.1`, 638 kompleksów leśnych BDL i prognozę pogody na żywo `+7 dni`)

---

## Spis treści

1. [Streszczenie wykonawcze](#1-streszczenie-wykonawcze)
2. [Sformułowanie problemu i cele badawcze](#2-sformułowanie-problemu-i-cele-badawcze)
3. [Źródła danych i potok przetwarzania (ETL)](#3-źródła-danych-i-potok-przetwarzania-etl)
4. [Przetwarzanie przestrzenne i inżynieria cech _Point-in-Time_](#4-przetwarzanie-przestrzenne-i-inżynieria-cech-point-in-time)
5. [Eksploracyjna analiza danych (EDA) i efekt opóźnienia opad–zbiory](#5-eksploracyjna-analiza-danych-eda-i-efekt-opóźnienia-opadzbiory)
6. [Protokół ewaluacji, podział czasowy i modele odniesienia](#6-protokół-ewaluacji-podział-czasowy-i-modele-odniesienia)
7. [Modelowanie uczenia maszynowego i ewaluacja końcowa](#7-modelowanie-uczenia-maszynowego-i-ewaluacja-końcowa)
8. [Architektura aplikacji interaktywnej (Streamlit)](#8-architektura-aplikacji-interaktywnej-streamlit)
9. [Ograniczenia badania, wnioski i planowane rozszerzenia](#9-ograniczenia-badania-wnioski-i-planowane-rozszerzenia)
10. [Rozwój systemu do wersji produkcyjnej v2 (`hgb_multiseason_v2.1`)](#10-rozwój-systemu-do-wersji-produkcyjnej-v2-hgb_multiseason_v21)

---

## 1. Streszczenie wykonawcze

Celem projektu było zaprojektowanie, implementacja oraz empiryczna weryfikacja systemu analityczno-predykcyjnego szacującego obfitość występowania grzybów jadalnych w lasach województwa dolnośląskiego (`30` powiatów). System integruje trzy heterogeniczne domeny danych:

1. **Dane obywatelskie (*citizen science*):** `518` raportów zbieraczy z portalu `grzyby.pl` z 9 tygodni jesieni 2025 r., z czego po wieloetapowej procedurze walidacji i filtracji jakościowej zakwalifikowano **`513` obserwacji treningowych** (`28 / 30` powiatów).
2. **Dane przestrzenne i siedliskowe:** granice administracyjne 30 powiatów (PRG / GUGiK), wskaźniki lesistości GUS oraz wektorowa próbka taksacyjna Banku Danych o Lasach (`N = 105` wydzieleń leśnych dla 18 powiatów).
3. **Dane meteorologiczne i glebowe:** ciągły (kompletny) szereg czasowy bez brakujących obserwacji obejmujący `2 910` rekordów dziennych (`30` powiatów $\times$ `97` dni od `2025-08-01` do `2025-11-05`) z reanalizy ECMWF ERA5-Land (Open-Meteo).

Najważniejsze konkluzje empiryczne z projektu:

- **Wolumen raportów nie jest równoważny obfitości owocników:** dzienna liczba zgłoszeń rośnie w weekendy **2,61-krotnie** ($14{,}56$ vs $5{,}58$ raportu/dobę, test Manna-Whitneya $p = 8 \cdot 10^{-6}$), podczas gdy rzeczywista wydajność zbioru (`yield_pcs_per_h`) pozostaje statystycznie niezmienna (mediana `15,0` vs `15,0 szt./h`, $p = 0{,}7259$).
- **Efekt opóźnienia opadów (*Lag Effect*):** skumulowana suma opadów w krótkim oknie 7-dniowym nie wyjaśnia wysypu (wykazuje słabą korelację ujemną $r = -0{,}101$). Istotny sygnał dodatni pojawia się dopiero dla **częstości dni z opadem ($\ge 1{,}0\text{ mm/dobę}$) w dłuższym horyzoncie czasowym**: `rainy_days_lag_14d_count` ($r = +0{,}262, \rho = +0{,}300, p < 10^{-8}$) oraz w oknie 21-dniowym (`rainy_days_lag_21d`: $r = +0{,}337, \rho = +0{,}368, p < 10^{-12}$).
- **Eliminacja pozornej dokładności przestrzennej i wycieku czasowego:** `34` raporty o rozdzielczości powiatowej nie są sztucznie przypisywane do pojedynczych wydzieleń leśnych, a wszystkie predyktory meteorologiczne w tabeli analitycznej (`70` atrybutów) oraz w module predykcji wyznaczane są ściśle do doby odcięcia `feature_cutoff_date = issued_at` ($t - H$).

---

## 2. Sformułowanie problemu i cele badawcze

### 2.1. Kontekst i motywacja

Owocnikowanie grzybów kapeluszowych jest procesem biologicznym uwarunkowanym historią uwilgotnienia ściółki i wierzchniej warstwy gleby w poprzedzających 1–3 tygodniach, reżimem termicznym powietrza i gleby (w tym występowaniem przymrozków) oraz składem gatunkowym drzewostanu (związki mikoryzowe z sosną, dębem, bukiem i świerkiem). Istniejące serwisy gromadzące obserwacje prezentują wyłącznie surowe relacje *post factum*, obarczone silnym błędem selekcji wynikającym z nierównomiernej aktywności zbieraczy w czasie (weekendowość) i przestrzeni (koncentracja w najpopularniejszych kompleksach leśnych).

### 2.2. Formalna definicja zadania predykcyjnego

Na podstawie audytu danych (`[GRZ-06]`, [`docs/data_audit.md`](docs/data_audit.md)) dla pojedynczej pary _(jednostka przestrzenna `region_id`, data docelowa `target_date`)_ zdefiniowano dwupostaciowy cel predykcji:

1. **Zadanie regresji (główne):** estymacja ciągłej wydajności zbioru **`yield_pcs_per_h`** wyrażonej w **`[szt./h]`** na jednego zbieracza (wartość $\ge 0{,}0$).
2. **Zadanie klasyfikacji 3-klasowej (pomocnicze dla prezentacji kartograficznej):** przypisanie dyskretnej kategorii obfitości **`abundance_class`**:
   - **`BRAK`**: $< 5{,}0\text{ szt./h}$ (`112` raportów, `21,83%` w zbiorze),
   - **`SREDNIO`**: $5{,}0\text{–}20{,}0\text{ szt./h}$ (`239` raportów, `46,59%`),
   - **`WYSYP`**: $> 20{,}0\text{ szt./h}$ (`162` raporty, `31,58%`).

**Fundamentalna reguła kontraktu danych (`NULL` vs `0.0`):**
Brak raportu w danej jednostce przestrzennej i dniu oznacza **brak obserwacji (`NULL`)**, nigdy zerowy zbiór. Wartość `0.0 szt./h` występuje wyłącznie wtedy, gdy zbieracz potwierdził wyjście do lasu i brak zebranych owocników (`45` jawnych raportów zerowych w zbiorze, tj. `8,77%`).

---

## 3. Źródła danych i potok przetwarzania (ETL)

Wszystkie zbiory źródłowe zostały ustandaryzowane, zweryfikowane automatycznymi testami jednostkowymi i powiązane relacyjnie wspólnym kluczem głównym **`region_id`** (4-znakowy kod TERYT powiatu, `"0201"`–`"0265"`).

| Źródło danych | Zakres i rozdzielczość | Skrypt odtwarzający | Artefakt wynikowy | Jakość i kompletność |
|---|---|---|---|---|
| **Portal `grzyby.pl`** (`[GRZ-03]`, `[GRZ-07]`) | 9 tygodniowych zrzutów (`2025-09-01` – `2025-11-02`), woj. dolnośląskie | `scripts/build_reports_dataset.py` | `data/processed/reports.parquet` (`518`), `reports.csv` (`513`) | `518` surowych $\rightarrow$ `513` ważnych treningowych (`5` wykluczono: `4` parki miejskie / brak lasu, `1` anomalia `250 szt./h`) |
| **GUGiK PRG, GUS, BDL** (`[GRZ-05]`, `[GRZ-08]`) | Granice `30` powiatów + próbka `105` wydzieleń BDL | `scripts/build_spatial_features.py` | `areas.geojson`, `forest_features.parquet` (`30`), `reports_spatial.parquet` (`518`) | `0` nieprzypisanych raportów; mnożnik łączenia = `1,0000`; `18/30` powiatów z profilem taksacyjnym BDL, `30/30` z lesistością GUS |
| **Open-Meteo ERA5-Land** (`[GRZ-04]`, `[GRZ-09]`) | Szereg dzienny dla centroidów `30` powiatów (`2025-08-01` – `2025-11-05`) | `scripts/fetch_pilot_weather.py` | `data/processed/weather_daily.parquet` (`2 910` wierszy) | `0` brakujących dni (`100%` kompletności); `31` dni bufora przed `2025-09-01`; jawny cache offline |

---

## 4. Przetwarzanie przestrzenne i inżynieria cech _Point-in-Time_

### 4.1. Unikanie pozornej dokładności przestrzennej (`[GRZ-08]`)

Na portalu `grzyby.pl` część zgłoszeń wskazuje konkretną miejscowość (`484` raporty sklasyfikowane jako `point_precise`, w tym `479` ważnych treningowo), natomiast część podaje wyłącznie nazwę powiatu (`34` raporty `county_aggregate`). W projekcie wyeliminowano problem pozornej dokładności (*False Precision*):

- Raporty o dokładności powiatowej oznaczono flagą `point_represents_specific_forest = False` i powiązano relacyjnie za pomocą klucza głównego `region_id` z cechami zagregowanymi całego powiatu, bez losowego przypisywania do konkretnego wydzielenia leśnego.
- Wszystkie obliczenia powierzchni ($\text{ha}$, $\text{km}^2$), odległości do centroidu powiatu oraz złączenia przestrzenne (`gpd.sjoin` wykorzystujące indeks przestrzenny *R-tree* / *STRtree*) wykonywano w metrycznym układzie współrzędnych płaskich prostokątnych **`EPSG:2180`** (PUWG 1992, odwzorowanie Gaussa-Krügera). Geometrie wektorowe przeznaczone do prezentacji kartograficznej zapisano w geograficznym układzie odniesienia **`EPSG:4326`** (WGS 84) o współrzędnych kątowych.
- Złączenie tabel zachowało ścisłą relację kardynalną **1:1** (`multiplication_factor = 1.0000`).
- Przypisywanie zmiennych meteorologicznych z siatki ERA5-Land do poligonów powiatów poprzez próbkowanie w centroidzie stanowi aproksymację wynikającą z problemu zmiany nośnika przestrzennego (*Change of Support Problem* / *point-to-polygon support mismatch*).

### 4.2. Cechy _Point-in-Time_ i wejście do prognoz (`[GRZ-10]`, `[GRZ-15]`)

W module `src/features.py` zbudowano tabelę analityczną [`data/processed/features.parquet`](data/processed/features.parquet) (`513` wierszy $\times$ `70` atrybutów) przy ścisłej separacji czasowej:

- `observation_date` / `target_date` ($t$) – data grzybobrania / dzień prognozowany,
- `issued_at` ($t_0 = t - H$) – data wystawienia prognozy,
- `feature_cutoff_date` ($t_{\text{cutoff}} = t_0$) – granica dostępności danych pogodowych.

Wszystkie okna opadowe i temperaturowe o długości $k \in \{3, 7, 14, 21\}$ dni obejmują wyłącznie domknięty przedział $[t_{\text{cutoff}} - (k - 1),\; t_{\text{cutoff}}]$. Dla horyzontu bazowego $H = 1$ dzień okno 7-dniowe wynosi $[t - 7,\; t - 1]$ i **nigdy nie wykorzystuje obserwacji meteorologicznych z dnia zbioru $t$**.

W ramach zadania `[GRZ-15]` (`src/inference_features.py`, `scripts/build_prediction_inputs.py`) opracowano zunifikowany generator wektorów cech wejściowych do predykcji dla wybranych obszarów i horyzontów $H \in \{1, 2, 3\}$ dni, który:

- gwarantuje 100% zgodności nazw, jednostek i typów **42 cech modelowych** ze słownikiem treningowym `FEATURE_DICTIONARY`,
- w symulacji historycznej generuje identyczny wektor cech nawet po usunięciu wszystkich obserwacji meteorologicznych dla `date > issued_at`,
- zachowuje `NULL` (nigdy `0.0`) dla niekompletnej historii pogodowej (`PARTIAL_HISTORY`) oraz powiatów pozbawionych profilu taksacyjnego BDL (`COMPLETE_WEATHER_NO_BDL_STAND`), natomiast zapytania spoza granic województwa dolnośląskiego jawnie blokuje lub oznacza jako `OUT_OF_COVERAGE`.

---

## 5. Eksploracyjna analiza danych (EDA) i efekt opóźnienia opad–zbiory

Analizę eksploracyjną przeprowadzono w skrypcie `scripts/run_eda_and_lag_analysis.py` oraz notatniku `notebooks/01_eda_lag_effect.ipynb` na zwalidowanej próbie **`n = 513` obserwacji** (`[GRZ-11]`, [`docs/eda_and_lag_analysis.md`](docs/eda_and_lag_analysis.md)).

### 5.1. Rozkład wydajności zbioru i koncentracja przestrzenna

![Rozkład wydajności grzybobrania oraz koncentracja przestrzenna raportów (n = 513)](docs/figures/eda_01_yield_and_reports_distribution.png)
_Rys. 1. Rozkład zmiennej docelowej `yield_pcs_per_h` oraz rozkład przestrzenny `n = 513` zwalidowanych raportów w 28 aktywnych powiatach woj. dolnośląskiego (współczynnik koncentracji Giniego = `0,5443` dla 30 powiatów; `0217` strzeliński i `0262` m. Legnica bez raportów)._

Średnia wydajność w próbie `n = 513` wynosi **`18,59 szt./h`** ($\text{SD} = 18{,}00$), mediana **`15,0 szt./h`** ($\text{IQR} = [5{,}0;\; 30{,}0]\text{ szt./h}$, zakres `0,0–120,0 szt./h`, skośność `1,869`). Najwyższą gęstość przestrzenną zgłoszeń odnotowano w dużych kompleksach leśnych: w powiecie bolesławieckim `0201` (`101` raportów, `19,69%`), oleśnickim `0214` (`59`) i milickim `0213` (`58`). Należy zaznaczyć, że zarówno wartość współczynnika Giniego (`0,5443`), jak i obserwowane korelacje na poziomie powiatowym są wrażliwe na przyjęty podział terytorialny (problem modyfikowalnych jednostek przestrzennych, *MAUP — Modifiable Areal Unit Problem*).

### 5.2. Oddzielenie obfitości raportów od obfitości grzybów

![Sezonowość tygodniowa oraz porównanie dni roboczych i weekendów (n = 513 raportów, N = 63 dni)](docs/figures/eda_02_seasonality_and_volume_vs_yield.png)
_Rys. 2. Porównanie dziennej liczby zgłoszeń oraz wydajności zbioru (`yield_pcs_per_h`) w dni robocze (`N = 45` dni, `n = 251` raportów) i weekendy (`N = 18` dni, `n = 262` raporty)._

W analizie danych obywatelskich potwierdzono empirycznie kluczowe rozróżnienie:

- **Wolumen raportów (liczba zgłoszeń/dobę):** rośnie w weekendy **2,61-krotnie** (`14,56` vs `5,58` raportu/dobę, $U = 698{,}0$, $p = 8{,}0 \cdot 10^{-6}$).
- **Obfitość owocników (`yield_pcs_per_h`):** brak istotnej statystycznie różnicy między dniami roboczymi a weekendami (mediana identyczna: `15,0` vs `15,0 szt./h`, średnia `18,07` vs `19,08 szt./h`, $U = 33\,468{,}0$, $p = 0{,}7259$). Liczba zgłoszeń odzwierciedla zatem dostępność czasową zbieraczy, a nie zagęszczenie grzybów w lesie.

### 5.3. Efekt opóźnienia opadów (_Lag Effect_ 1–21 dni)

![Porównanie okien opadów i dni deszczowych przed zbiorem (n = 513)](docs/figures/eda_03_precipitation_lag_comparison.png)
_Rys. 3. Związek okien opadów oraz liczby dni z opadem ($\ge 1\text{ mm/dobę}$) z wydajnością i klasami obfitości zbioru (`BRAK`: $n=112$, `SREDNIO`: $n=239$, `WYSYP`: $n=162$) dla próby `n = 513`._

Zestawienie wybranych korelacji z wydajnością `yield_pcs_per_h` (`n = 513`, dla `pine_share_pct` `n = 433`):

| Cecha (`features.parquet`) | Opis | Pearson $r$ ($p$) | Spearman $\rho$ ($p$) | Kruskal-Wallis $H$ ($p$) |
|---|---|---:|---:|---:|
| `precip_cutoff_1d_mm` | Opad w dobie $t-1$ `[mm]` | `-0,088` (`0,046`) | `-0,048` (`0,275`) | `5,40` (`0,067`) |
| `precip_lag_7d_mm` | Suma opadów 7d `[mm]` | `-0,101` (`0,022`) | `-0,131` (`0,003`) | `30,70` (`< 0,0001`) |
| `precip_lag_14d_mm` | Suma opadów 14d `[mm]` | `-0,005` (`0,916`) | `-0,009` (`0,845`) | `29,69` (`< 0,0001`) |
| `precip_slice_15_21d_mm` | Opad w 3. tyg. `[t-21..t-15]` `[mm]` | `+0,087` (`0,049`) | **`+0,180`** (`0,00004`) | `33,25` (`< 0,0001`) |
| `rainy_days_lag_7d_count` | Dni z opadem $\ge 1\text{ mm}$ w 7d | `+0,150` (`0,0007`) | `+0,145` (`0,0010`) | `13,40` (`0,0012`) |
| `rainy_days_lag_14d_count` | Dni z opadem $\ge 1\text{ mm}$ w 14d | **`+0,262`** (`< 0,0001`) | **`+0,300`** (`< 0,0001`) | `38,28` (`< 0,0001`) |
| `rainy_days_lag_21d` _(k=21)_ | Dni z opadem $\ge 1\text{ mm}$ w 21d | **`+0,337`** (`< 0,0001`) | **`+0,368`** (`< 0,0001`) | `52,14` (`< 0,0001`) |
| `forest_cover_pct` | Lesistość powiatu BDL `[%]` | **`+0,197`** (`< 0,0001`) | **`+0,222`** (`< 0,0001`) | `17,14` (`0,0002`) |
| `pine_share_pct` (`n=433`) | Udział sosny wg BDL `[%]` | **`+0,161`** (`0,0008`) | **`+0,241`** (`< 0,0001`) | `30,07` (`< 0,0001`) |

**Główna konkluzja empiryczna:** Częstość dni deszczowych w oknie 14–21 dni wykazuje istotnie wyższą korelację rangową ze zbiorami niż skumulowana suma milimetrów opadu z ostatnich 7 dni, ponieważ długotrwałe utrzymanie wilgotności ściółki sprzyja rozwojowi grzybni, natomiast opad bezpośrednio przed dniem zbioru (`t-1`) koreluje ujemnie z raportowaną wydajnością. Analiza wrażliwości wykazała, że wykluczenie Top-1, Top-3, a nawet Top-5 najliczniej reprezentowanych powiatów nie zmienia znaku ani istotności statystycznej zależności dla `rainy_days_lag_14d_count` ($r = +0{,}265, \rho = +0{,}314, p = 4{,}2 \cdot 10^{-5}$).

---

## 6. Protokół ewaluacji, podział czasowy i modele odniesienia

Aby wyeliminować przeciek informacji z przyszłości oraz rozdzielanie raportów z tych samych dni wyjazdowych pomiędzy podzbiory, w `[GRZ-13]` (`src/evaluation.py`, `src/baseline.py`, [`docs/evaluation_protocol.md`](docs/evaluation_protocol.md)) ustanowiono deterministyczny **podział czasowy poza oknem treningowym (*Temporal Split*)** dla `513` zweryfikowanych obserwacji:

| Podzbiór | Zakres dat | Liczba raportów | Udział | Pokryte powiaty | Średnia / Mediana `yield_pcs_per_h` | Rozkład `BRAK / SREDNIO / WYSYP` |
|---|---|---:|---:|---:|---:|---|
| **Treningowy (Train)** | `2025-09-01` – `2025-10-12` (Tyg. 1–6) | **`386`** | `75,24%` | `27 / 30` | `16,55` / `13,50 szt./h` | `97` (`25,1%`) / `182` (`47,2%`) / `107` (`27,7%`) |
| **Testowy (Test)** | `2025-10-13` – `2025-11-02` (Tyg. 7–9) | **`127`** | `24,76%` | `21 / 30` | `24,76` / `20,00 szt./h` | `15` (`11,8%`) / `57` (`44,9%`) / `55` (`43,3%`) |

_(Dodatkowo zdefiniowano podział 3-częściowy do strojenia hiperparametrów: Train `N = 333` do `2025-10-05`, Val `N = 111` `2025-10-07..10-19`, Test `N = 69` `2025-10-20..11-02`)._

### Wyniki modeli odniesienia na zbiorze testowym ($N = 127$, estymacja parametrów wyłącznie na `Train`)

| Zadanie | Model odniesienia | MAE `[szt./h]` | RMSE `[szt./h]` | Spearman $\rho$ | $R^2$ | Macro-F1 | Weighted-F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| **Regresja** | Global Mean (`16,55 szt./h`) | **`15,726`** | `23,746` | `0,0000` | `-0,1356` | — | — |
| **Regresja** | Global Median (`13,50 szt./h`) | `16,433` | `24,966` | `0,0000` | `-0,2553` | — | — |
| **Regresja** | Powiat Historical Mean | **`15,286`** | `23,348` | `0,3156` | `-0,0979` | — | — |
| **Klasyfikacja** | Majority Class (`SREDNIO`) | — | — | — | — | **`0,2065`** | `0,2781` |
| **Klasyfikacja** | Powiat Historical Majority | — | — | — | — | **`0,3918`** | `0,3884` |
| **Klasyfikacja** | Stratified Random (`seed=42`) | — | — | — | — | `0,3512` | `0,3927` |

> **Uwaga dotycząca $R^2$:** W walidacji czasowej poza okresem treningowym średnia zbioru testowego (`24,76 szt./h`) odbiega od średniej treningowej (`16,55 szt./h`), przez co stałe estymatory treningowe uzyskują ujemne wartości współczynnika determinacji $R^2$. Główną metryką regresji jest zatem **MAE** oraz korelacja rangowa **Spearmana**, natomiast główną metryką klasyfikacji **Macro-F1** (ponieważ klasyfikator większościowy *Majority Class* osiąga `0,0` czułości dla klas `BRAK` oraz `WYSYP`).

**Ustalony cel oceny dla modeli uczenia maszynowego (`[GRZ-14]` i `[GRZ-17]`):**

- Regresja: testowe **MAE $< 14,5\text{ szt./h}$** oraz **Spearman $\rho > 0{,}20$** (bez założenia, że model ML musi bezwarunkowo przewyższyć modele odniesienia).
- Klasyfikacja: testowe **Macro-F1 $> 0{,}45$** przy niezerowej czułości dla wszystkich 3 klas.

---

## 7. Modelowanie uczenia maszynowego i ewaluacja końcowa

### 7.1. Architektura kompletnego potoku przetwarzania (`[GRZ-14]`, `rf_pipeline_v1.0`)
W module `src/model_pipeline.py` (skrypt `scripts/train_model.py`) wytrenowano i zserializowano dwa samowystarczalne potoki `sklearn.pipeline.Pipeline` (`models/rf_yield_pipeline.joblib` dla regresji oraz `models/rf_abundance_pipeline.joblib` dla klasyfikacji), dopasowywane **wyłącznie na zbiorze treningowym (`Train`, $N = 386$)** bez dostrajania hiperparametrów do zbioru testowego (`retuned_on_test = False`):

1. **`DomainFeatureProcessor`:** wymusza odrzucenie rekordów syntetycznych (`is_demo == True`) oraz atrybutów *post hoc* na etapie walidacji wejścia, wyznacza wygładzone statystyki powiatowe (kodowanie docelowe z wygładzaniem bayesowskim — *Empirical Bayes Target Encoding*, `smoothing = 1.0`, z deterministycznym podstawieniem wartości rezerwowej — średniej globalnej — dla jednostek nieobecnych w zbiorze treningowym: `0217`, `0262`) oraz cechy różnicowe 2. i 3. tygodnia opadów (`precip_slice_8_14d_mm`, `precip_slice_15_21d_mm`, `forest_x_precip_21d`).
2. **`ColumnTransformer`:** dla zmiennych ciągłych stosuje `SimpleImputer(strategy="median", add_indicator=True)`, dzięki czemu `80` obserwacji z powiatów pozbawionych profilu taksacyjnego BDL otrzymuje jawne binarne wskaźniki braków (`missingindicator_*`), co eliminuje ryzyko błędnego utożsamienia braku danych taksacyjnych z zerowym udziałem gatunku; zmienne kategoryczne kodowane są przez `OneHotEncoder(handle_unknown="ignore")`.
3. **Estymatory końcowe:** `RandomForestRegressor(n_estimators=200, max_depth=5, min_samples_leaf=2, max_features=0.6)` oraz `RandomForestClassifier(n_estimators=100, max_depth=4, class_weight=...)`.

### 7.2. Wyniki modelu na odłożonym zbiorze testowym ($N = 127$, `2025-10-13` – `2025-11-02`)

| Zadanie | Model | MAE `[szt./h]` | RMSE `[szt./h]` | Spearman $\rho$ | Macro-F1 | Weighted-F1 |
|---|---|---:|---:|---:|---:|---:|
| **Regresja** | **RandomForestRegressor (`rf_yield_pipeline`)** | **`14,669`** | **`22,292`** | **`+0,3662`** | — | — |
| **Regresja** | GradientBoostingRegressor (porównawczy) | `14,793` | `22,536` | `+0,3500` | — | — |
| **Regresja** | _Model odniesienia: Powiat Historical Mean_ | _`15,286`_ | _`23,348`_ | _`+0,3156`_ | — | — |
| **Regresja** | _Model odniesienia: Global Mean (`16,55 szt./h`)_ | _`15,726`_ | _`23,746`_ | _`0,0000`_ | — | — |
| **Klasyfikacja** | **RandomForestClassifier (`rf_abundance_pipeline`)** | — | — | — | **`0,4518`** | **`0,4655`** |
| **Klasyfikacja** | _Model odniesienia: Powiat Historical Majority_ | — | — | — | _`0,3918`_ | _`0,3884`_ |
| **Klasyfikacja** | _Model odniesienia: Majority Class (`SREDNIO`)_ | — | — | — | _`0,2065`_ | _`0,2781`_ |

- **Ważność predyktorów (*Feature Importances*):** najwyższą ważność w regresorze uzyskały zmienne meteorologiczno-glebowe (`wind_speed_mean_7d_kmh`, `precip_slice_15_21d_mm`, `precip_lag_14d_mm`, `temp_min_lag_3d_c`, `temp_min_night_c`, `soil_temperature_0_7cm_c`) w połączeniu z wygładzonymi statystykami historycznymi powiatu (`county_hist_mean_smoothed`, `county_hist_wysyp_rate`).

### 7.3. Analiza błędów w przekroju horyzontów, klas i regionów (`[GRZ-17]`)

Szczegółowa ewaluacja zapisana w [`docs/model_evaluation_and_errors.md`](docs/model_evaluation_and_errors.md) i [`data/processed/heldout_error_analysis.json`](data/processed/heldout_error_analysis.json) wyznaczyła granice zaufania do estymatora:

1. **Degradacja jakości predykcji wraz z horyzontem ($H = 1, 2, 3$ dni, wejście *Point-in-Time* z `[GRZ-15]`):**
   - **`H = 1` dzień:** MAE = **`14,669`**, Spearman = **`+0,3662`**, Macro-F1 = **`0,4518`** (przewyższa wszystkie modele odniesienia).
   - **`H = 2` dni:** MAE = `14,707`, Spearman = `+0,3567`, Macro-F1 = **`0,3686`** *(poniżej modelu odniesienia na poziomie powiatu `0,3918`)*.
   - **`H = 3` dni:** MAE = `15,161`, Spearman = `+0,2993`, Macro-F1 = **`0,3809`** *(poniżej modelu odniesienia na poziomie powiatu `0,3918`)*.
   - *Wniosek:* klasyfikator trenowany z odcięciem $H=1$ **przewyższa model odniesienia wyłącznie dla prognozy na kolejną dobę ($H=1$)**.
2. **Tłumienie wariancji predykcji według klas (`BRAK / SREDNIO / WYSYP`):**
   - Najniższy błąd uzyskiwany jest w dominującej klasie **`SREDNIO`** ($N = 57$, **MAE = `6,19 szt./h`**).
   - Dla klasy **`BRAK`** ($N = 15$) MAE wynosi `12,37 szt./h` (dodatnie obciążenie estymatora), natomiast dla skrajnych wysypów **`WYSYP`** ($N = 55$) MAE rośnie do **`24,08 szt./h`** — obserwuje się wyraźną regresję do średniej wynikającą z ograniczonej głębokości drzew (`max_depth=5`), przez co wartości odstające rzędu `100,0 szt./h` (m.in. w `0213 powiat milicki`, $N = 25$, `MAE = 27,21 szt./h`) zaniżane są do przedziału `18–22 szt./h`.
   - *Uwaga metodologiczna dotycząca reszt przestrzennych:* ponieważ estymatory drzewiaste nie modelują jawnie relacji sąsiedztwa przestrzennego, w dalszych pracach zaleca się formalną weryfikację autokorelacji przestrzennej reszt (np. za pomocą globalnego testu $I$ Morana względem macierzy wag przestrzennych $W$), której w ramach bieżącej ewaluacji nie wyznaczono numerycznie.
3. **Pokrycie regionalne i przestrzenno-czasowa dyfuzja zjawiska:**
   - W okresie testowym wystąpiło **`21 / 30` powiatów**, natomiast **`9` powiatów** nie posiadało ani jednej obserwacji testowej. Z uwagi na braki przestrzenno-czasowe w `9` powiatach oraz koncentrację `42,50%` obserwacji w 3 powiatach, **pokrycie danych z jednego sezonu nie pozwala na wiarygodne potwierdzenie ani odrzucenie hipotezy o przestrzenno-czasowej dyfuzji (propagacji) fali owocnikowania**.
4. **Kalibracja i niepewność:**
   - Surowa predykcja regresyjna (`predicted_yield_pcs_per_h`), heurystyczny wskaźnik kompletności/dopasowania (`confidence_score` z zakresu `0,0–1,0`) oraz niekalibrowane częstości głosów drzew klasyfikatora **nie stanowią dobrze skalibrowanej estymaty prawdopodobieństwa *a posteriori*** wystąpienia wysypu.

---

## 8. Architektura aplikacji interaktywnej (Streamlit)

Aplikacja uruchomiona w `app.py` (moduły `src/data_loader.py`, `src/prediction_service.py`, `src/geo_utils.py`, `src/ranking.py`, `src/refresh_pipeline.py`, `src/deployment_check.py`, `src/config.py`) realizuje interaktywny pulpit przestrzenny oparty na PyDeck oraz kontrakcie danych (`docs/data_contract.md`).

### Funkcjonalności zrealizowane (`[GRZ-02]`, `[GRZ-05]`, `[GRZ-12]`, `[GRZ-16]`–`[GRZ-21]`, `[GRZ-23]`):

- **Mapa prognoz ML i integracja potoku przetwarzania (`[GRZ-16]`):** zintegrowano generator wejścia *Point-in-Time* (`[GRZ-15]`) z zserializowanymi potokami `.joblib` (`[GRZ-14]`). Aplikacja obsługuje **`4 500` prekomputowanych prognoz** (`data/processed/predictions.csv`, `2025-10-13` – `2025-11-06`, `H = 1`) oraz przeliczanie w czasie rzeczywistym dla horyzontów `H = 1..3` dni.
- **Ścisłe rozdzielenie źródeł i skala `szt./h`:** wyraźne rozróżnienie etykiet `[WYNIK ML]`, `[WYNIK REGUŁOWY]`, `[OBSERWACJE TERENOWE]` i `[DANE DEMONSTRACYJNE (MOCK)]`; obszary o niepełnej historii otrzymują status `NIEDOSTEPNY` (`NULL`) zamiast arbitralnej wartości liczbowej.
- **Tryb rzeczywistych obserwacji (`N = 513`, `is_demo = False`, `[GRZ-12]`):** mapa 30 powiatów z wizualizacją kartogramową wydajności lub pokrycia raportami, obsługą `BRAK DANYCH` (`0217`, `0262`), warstwą punktową obejmującą wyłącznie `479` precyzyjnych lokalizacji (`point_precise`) oraz weryfikacją 1:1 z rekordami źródłowymi.
- **Uczciwa komunikacja ograniczeń i panel jakości danych (`[GRZ-17]`, `[GRZ-18]`):** panel [`docs/result_and_data_quality_panel.md`](docs/result_and_data_quality_panel.md) wyjaśnia znaczenie barwy poligonu, daty danych i prognozy, pokrycie wybranego powiatu raportami, spadek jakości klasyfikatora poniżej modelu odniesienia dla `H = 2–3` dni, nieskalibrowany charakter wskaźnika kompletności danych (przemianowanego w interfejsie z dawnego pola `Pewność` na heurystykę kompletności bez deklaracji lokalnej pewności statystycznej) oraz obsługę niewspieranego gatunku.
- **Ranking obszarów w zadanym promieniu (`[GRZ-21]`):** moduł `src/ranking.py` ([`docs/area_ranking.md`](docs/area_ranking.md)) szereguje powiaty według odległości sferycznej (ortodromicznej) wyznaczonej wzorem *haversine* na sferycznym przybliżeniu układu `EPSG:4326` od punktu odniesienia do centroidu powiatu (z jawnym zastrzeżeniem braku wyznaczania tras drogowych), nadając obszarom pozbawionym pokrycia danych (`NIEDOSTEPNY`) najniższy priorytet sortowania i umieszczając je na końcu listy rankingowej.
- **Bezpieczne odświeżanie danych i oznaczanie wyników archiwalnych (`[GRZ-20]`):** moduł `src/refresh_pipeline.py` ([`docs/refresh_procedure.md`](docs/refresh_procedure.md)) realizuje atomowy zapis przez plik tymczasowy (ochrona przed nadpisaniem przy błędzie pobierania), generuje manifest `data/processed/refresh_manifest.json` oraz wyświetla jawny baner ostrzegawczy `STALE_ARCHIVE` w `app.py` dla wyników z archiwum sezonu 2025.
- **Wdrożenie w środowisku chmurowym i procedura awaryjna (`[GRZ-19]`):** aplikacja została wdrożona i zweryfikowana po restarcie kontenera na Streamlit Community Cloud pod publicznym adresem **`https://grzybobranie.streamlit.app/`** (Python `3.12`, konfiguracja `.streamlit/config.toml`, `src/deployment_check.py`, [`docs/deployment_and_runbook.md`](docs/deployment_and_runbook.md) oraz skrypt lokalnego uruchomienia awaryjnego `scripts/run_local_presentation.ps1`).
- **Weryfikacja E2E przepływu użytkownika (`[GRZ-23]`):** przetestowano `10/10` scenariuszy użytkownika (`S01–S10`) lokalnie oraz w środowisku produkcyjnym (`scripts/verify_user_flow_grz23.py`, [`docs/e2e_user_flow_verification.md`](docs/e2e_user_flow_verification.md), `data/processed/e2e_scenarios_report.json`), dodano obsługę pustego filtra przestrzennego, automatyczne przełączenie na tryb predykcji na żywo przy braku `predictions.csv` oraz wbudowany w interfejs 4-krokowy przewodnik demonstracji (`24/24` testy jednostkowe zakończone powodzeniem).

![Widok trybu Archiwum zbiorów (szczyt jesieni 2025) z kartogramem powiatów i warstwą punktową raportów](docs/figures/ui_03_v2_archive_reports_map.png)

_Rys. 4. Tryb eksploracji archiwalnych obserwacji terenowych (`Archiwum zbiorów`, okno `2025-10-01` – `2025-10-15`): panel metryk zbiorczych oraz mapa kartogramowa powiatów połączona z warstwą punktową zweryfikowanych raportów (`grzyby.pl`)._

<img src="docs/figures/ui_04_v2_sidebar_settings.png" alt="Panel boczny z ustawieniami zaawansowanymi silnika predykcji i warstw GIS" width="300" />

_Rys. 5. Panel boczny (`Ustawienia zaawansowane`) umożliwiający wybór silnika predykcji (`Model ML v2.0`), skali barwnej mapy, przełączenie bezpiecznika zimowo-mrozowego oraz wyświetlenie próbki taksacyjnej wydzieleń BDL (`N = 105`)._

### Funkcjonalności domknięte w ramach zamknięcia projektu (`[GRZ-24]`):

- `[x]` Zweryfikowano odtwarzalność potoku przetwarzania, uzupełniono `README.md` (w tym ograniczenia udostępniania `data/raw/` oraz `.env`) oraz przygotowano wspólny scenariusz demonstracji [`docs/demo_presentation_scenario.md`](docs/demo_presentation_scenario.md) i lokalne skrypty awaryjne (`scripts/run_local_presentation.ps1`, `scripts/run_local_presentation.sh`).

---

## 9. Ograniczenia badania, wnioski i planowane rozszerzenia

### 9.1. Zidentyfikowane ograniczenia

1. **Błąd selekcji (*selection bias*), efekt brzegowy i MAUP:** w próbie MVP z jesieni 2025 r. `42,50%` obserwacji pochodzi z 3 powiatów (`0201`, `0214`, `0213`), a 2 powiaty (`0217`, `0262`) nie posiadały żadnego raportu. Ponadto ograniczenie obszaru badania do granic województwa dolnośląskiego wprowadza **efekt brzegowy (*edge effect*)** (ucięcie sąsiedztwa na granicy regionu i konieczność przypisywania najbliższego powiatu z obszaru pilotażowego dla zapytań spoza regionu), a agregacja do jednostek administracyjnych podlega efektowi **MAUP**.
2. **Szum pomiarowy etykiety i rzadkość deklaracji gatunkowych w jednym sezonie:** wartości `szt./h` są subiektywnie szacowane przez zbieraczy (częste zaokrąglenia do `10, 15, 20, 30`), a w próbie jesieni 2025 **`55,17%` (`283 / 513`)** wpisów stanowią kosze mieszane lub brak deklaracji gatunku (`NULL`) — ograniczenie to złagodzono w wersji `v2` poprzez rozszerzenie zbioru o sezony `2022–2025` (`3 523` unikalne obserwacje).
3. **Zmiana nośnika przestrzennego (*Change of Support Problem*) i anizotropia siatki pogodowej:** reanaliza ERA5-Land udostępniana jest w anizotropowej siatce geograficznej o rozdzielczości $0{,}1^\circ \times 0{,}1^\circ$ (odpowiadającej na szerokości geograficznej Polski ok. $7{,}0 \times 11{,}1\text{ km}$), co przy próbkowaniu w centroidach nieregularnych powiatów (`v1`) rodzi niezgodność nośników przestrzennych (*point-to-polygon support mismatch*). W wariancie `v1` szczegółowy skład gatunkowy drzewostanu BDL był dostępny dla `18 / 30` powiatów (`80` z `513` raportów miało `NULL` w atrybutach gatunkowych BDL); w wariancie `v2` zastąpiono go warstwą **638 poligonów kompleksów leśnych BDL**.
4. **Korelacja obserwacyjna a wnioskowanie przyczynowe:** w danych obserwacyjnych zmienne meteorologiczne współwystępują z naturalnym cyklem fenologicznym (przejście lato–jesień–zima).

### 9.2. Oddzielenie wykonanych funkcji od planowanych rozszerzeń (Post-MVP)

| Zrealizowane w projekcie (`MVP v1` + rozszerzenie `v2`) | Planowane rozszerzenia (Post-MVP) |
| --- | --- |
| Automatyczny ETL raportów `grzyby.pl` (`2022–2025`), pogody Open-Meteo (archiwum + prognoza `+7 dni`) i warstw BDL (`638` kompleksów leśnych) | Cykliczne automatyczne odświeżanie i przyrostowe pobieranie prognoz pogody |
| Predykcja w skali 30 powiatów (`v1`) oraz 638 poligonów kompleksów leśnych BDL (`v2`) z bezpośrednim odnośnikiem do Google Maps | Wyznaczanie czasu dojazdu drogowego (OSRM / routing) oraz integracja danych radarowych IMGW w siatce $1\text{ km}$ |
| Odległość sferyczna (*haversine*) do centroidu oraz geolokalizacja GPS (`src/location_service.py`) | System kont użytkowników oraz rejestracja nowych obserwacji terenowych bezpośrednio w aplikacji |
| Model ogólny `v1`, wielosezonowy model monotoniczny `v2` (`hgb_multiseason_v2.1`) oraz 5 klasyfikatorów gatunkowych (`ROC-AUC 0,63–0,74`) | Doszkalanie na kolejnych sezonach po 2025 r., formalny test $I$ Morana dla reszt oraz kalibracja prawdopodobieństw *a posteriori* |

---

## 10. Rozwój systemu do wersji produkcyjnej v2 (`hgb_multiseason_v2.1`)

Po zamknięciu zakresu MVP (`v1`) system rozszerzono na gałęzi `main` do wersji **`v2`** (`app.py`, z zachowaniem klasycznego pulpitu audytowego w `app_v1_classic.py`), ograniczając wybrane źródła błędu zidentyfikowane w wersji MVP:

| Obszar | Wersja MVP (`v1`) | Wersja produkcyjna (`v2`) |
|---|---|---|
| **Punkt wyjścia użytkownika** | Ręczny wybór powiatu/daty w panelu bocznym | Pasek lokalizacji u góry (`src/location_service.py`): miejscowość/wieś/powiat lub geolokalizacja GPS |
| **Horyzont czasu i pogoda** | Wyłącznie archiwum jesień 2025 (`predictions.csv`) | Pogoda na żywo + prognoza **+7 dni** z Open-Meteo (`src/live_weather.py`): klikalna oś **Dziś .. +7 dni** + tryb *Archiwum zbiorów* |
| **Rozdzielczość przestrzenna mapy** | 30 rozległych poligonów powiatów | **638 poligonów kompleksów leśnych BDL** (`src/forest_grid_service.py`) wyodrębnionych z wyłączeniem obszarów zurbanizowanych i rolnych (operacja maskowania / różnicy przestrzennej) + pinezka Google Maps |
| **Rekomendacja gatunków** | Ręczny mnożnik siedliskowy wagi powiatu | **5 osobnych klasyfikatorów ML gatunków** (`models/species_pipeline_v2.joblib`) z fenologią, wysokością n.p.m. i składem BDL |
| **Interfejs (`UI/UX`)** | Rozbudowany dashboard akademicki | Układ `1 → 2 → 3`: lokalizacja → oś `+7 dni` → 3 karty odpowiedzi (*Werdykt*, *Najlepszy las + weekend*, *5 gatunków*) → mapa lasów |

![Ekran główny wersji v2 z osią 8-dniowej prognozy na żywo oraz trzema kartami odpowiedzi](docs/figures/ui_01_v2_main_forecast.png)

_Rys. 6. Główny widok aplikacji produkcyjnej `v2` (`app.py`, zapytanie dla Bolesławca w promieniu `60 km`): pasek lokalizacji, 8-dniowa oś symulacji `Dziś .. +7 dni` zasilana na żywo z Open-Meteo oraz karty werdyktu poza sezonem (`0,0 szt./h`), rekomendacji leśnictwa z odnośnikiem do Google Maps i szans dla 5 gatunków._

![Mapa 638 kompleksów leśnych BDL wraz z listą rekomendowanych lasów i zastrzeżeniem ewaluacyjnym](docs/figures/ui_02_v2_forest_grid_map.png)

_Rys. 7. Rozdzielczość przestrzenna wersji `v2`: mapa 638 wyodrębnionych poligonów kompleksów leśnych BDL (z wyłączeniem obszarów zurbanizowanych i rolnych), lista rankingowa Top-6 lasów w promieniu `60 km` z nawigacją oraz stopka informująca o granicach zaufania modelu (`[GRZ-17]`)._

### 10.1. Wielosezonowy zbiór `2022–2025` i model monotoniczny `hgb_multiseason_v2.1`
- **Rozszerzone dane treningowe (`scripts/fetch_grzyby_multiseason.py`, `scripts/align_multiseason_weather.py`):** zgromadzono **`3 523` unikalne obserwacje** z lat `2022–2025` (`3 900` rekordów treningowych wraz z `54` syntetycznymi obserwacjami brzegowymi reprezentującymi okresy suszy oraz spoczynku zimowego; wagi czasowe sezonów: `2022: 0.5`, `2023: 0.95`, `2024: 0.85`, `2025: 1.8`). Indeksowanie przestrzenne oparte na strukturze *R-tree* przyspiesza zapytania promieniowe po `638` poligonach kompleksów leśnych.
- **Architektura z więzami monotonicznymi (`src/model_v2.py`, `scripts/train_model_v2.py`):** `V2DomainFeatureProcessor` + `TransformedTargetRegressor(log1p/expm1)` oparty na `HistGradientBoostingRegressor(loss='absolute_error')` z jawnymi więzami monotonicznymi `monotonic_cst` (`+1` dla opadów `14–21d`, wilgotności gleby i lesistości; `-1` dla liczby nocy z przymrozkiem `frost_nights_lag_7d_count`).
- **Weryfikacja własności monotonicznych i brzegowych estymatora (`models/model_v2_metadata.json`):**
  - jesień sucha: **`1,38 szt./h`**, jesień mokra: **`21,31 szt./h`**, mróz zimowy: **`0,22 szt./h`** (`monotonic_wet_ge_dry = True`).
- **Wyniki walidacji czasowej i wielosezonowej:**
  - Walidacja poza rokiem (*Leave-2025-Out*: trening `2022–2024`, $N = 2\,910$ $\rightarrow$ test cały rok `2025`, $N = 775$): **MAE = `12,196 szt./h`**, **RMSE = `17,184 szt./h`**, **Spearman $\rho = +0,4908$**, $R^2 = +0,0262$.
  - Odłożony test jesień 2025 (poziom kompleksu leśnego BDL, $N = 138$): **MAE = `14,858 szt./h`**, **RMSE = `20,968 szt./h`** (niższy błąd kwadratowy niż `22,293` w `v1`), **Spearman $\rho = +0,3197$**, dodatnie **$R^2 = +0,0771$**.
- **Skuteczność 5 klasyfikatorów gatunkowych (`ROC-AUC` na teście roku 2025):**
  - `podgrzybek_brunatny`: **`0,7368`** (`n=393`), `borowik_szlachetny`: **`0,6831`** (`n=309`), `kania`: **`0,6829`** (`n=96`), `kurka`: **`0,6479`** (`n=96`), `maslak_zwyczajny`: **`0,6255`** (`n=167`).
