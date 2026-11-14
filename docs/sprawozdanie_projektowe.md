# Sprawozdanie z realizacji projektu: „Gdzie na grzyby?”

**Tytuł projektu:** _Gdzie na grzyby? Przestrzenny system predykcji wysypu grzybów w oparciu o raporty zbieraczy (`grzyby.pl`), siedliska leśne (BDL) i meteorologię (Open-Meteo)_
**Autorzy:** Tomasz Broda (`T7hom`), Dawid Leśniak (`Ahuke`)
**Obszar pilotażowy:** Województwo dolnośląskie (`TERYT 02`, 30 powiatów, powierzchnia $19\,941{,}7\text{ km}^2$)
**Okres badawczy:** `2025-09-01` – `2025-11-02` (9 tygodni sezonu jesiennego; historia pogody od `2025-08-01`)
**Status dokumentu:** Wersja robocza v1.0 (obejmuje ukończone zadania `GRZ-01`–`GRZ-13` oraz `GRZ-15`; sekcje `GRZ-14`, `GRZ-16`–`GRZ-21` do uzupełnienia po zamknięciu prac modelowych i integracyjnych)

---

## Spis treści

1. [Streszczenie wykonawcze](#1-streszczenie-wykonawcze)
2. [Sformułowanie problemu i cele badawcze](#2-sformułowanie-problemu-i-cele-badawcze)
3. [Źródła danych i potok pozyskania (ETL)](#3-źródła-danych-i-potok-pozyskania-etl)
4. [Przetwarzanie przestrzenne i inżynieria cech _Point-in-Time_](#4-przetwarzanie-przestrzenne-i-inżynieria-cech-point-in-time)
5. [Eksploracyjna analiza danych (EDA) i efekt opóźnienia opad–zbiory](#5-eksploracyjna-analiza-danych-eda-i-efekt-opóźnienia-opadzbiory)
6. [Protokół ewaluacji, podział czasowy i modele odniesienia (Baseline)](#6-protokół-ewaluacji-podział-czasowy-i-modele-odniesienia-baseline)
7. [Modelowanie uczenia maszynowego i ewaluacja końcowa _(w trakcie prac)_](#7-modelowanie-uczenia-maszynowego-i-ewaluacja-końcowa-w-trakcie-prac)
8. [Architektura aplikacji interaktywnej (Streamlit)](#8-architektura-aplikacji-interaktywnej-streamlit)
9. [Ograniczenia badania, wnioski i planowane rozszerzenia](#9-ograniczenia-badania-wnioski-i-planowane-rozszerzenia)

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

## 7. Modelowanie uczenia maszynowego i ewaluacja końcowa _(w trakcie prac)_

> **Sekcja przygotowana pod uzupełnienie po zakończeniu `[GRZ-14]` oraz `[GRZ-17]`:**
>
> - `[ ]` Opis wytrenowanego pipeline'u ML (`[GRZ-14]` – model bazowy dla kategorii `"all"`, transformacje fitowane na `Train`, zapis artefaktu modelu).
> - `[ ]` Zestawienie metryk modelu ML (MAE, RMSE, Spearman $\rho$, Macro-F1, macierz pomyłek) z wynikami baseline'u z Rozdziału 6 na tym samym zbiorze testowym ($N = 127$).
> - `[ ]` Analiza błędów na odłożonych danych oraz ważność cech (_feature importance_) – ocena wkładu cech leśnych BDL vs cech meteorologicznych (`[GRZ-17]`).
> - `[ ]` Ocena hipotezy o przemieszczaniu się fali wysypu w przestrzeni (tylko jeśli pokrycie czasowo-przestrzenne powiatów w próbie pozwala na wiarygodną ocenę).

---

## 8. Architektura aplikacji interaktywnej (Streamlit)

Aplikacja uruchomiona w `app.py` (moduły `src/data_loader.py`, `src/geo_utils.py`, `src/config.py`) realizuje interaktywny pulpit przestrzenny oparty na PyDeck i kontrakcie danych (`docs/data_contract.md`).

### Funkcjonalności zrealizowane (`[GRZ-02]`, `[GRZ-05]`, `[GRZ-12]`):

- **Tryb rzeczywistych obserwacji (`N = 513`, `is_demo = False`):** mapa 30 powiatów Dolnego Śląska z kolorowaniem według średniej wydajności (`observed_yield`) lub pokrycia raportami (`report_coverage`).
- **Jawna obsługa braku danych:** powiaty bez zgłoszeń (`0217` strzeliński i `0262` m. Legnica w widoku całego sezonu) wyświetlane są jako `BRAK DANYCH` (`NULL`), a nie `0,0 szt./h`.
- **Ochrona przed pozorną dokładnością:** warstwa punktowa na mapie prezentuje wyłącznie `479` precyzyjnych lokalizacji (`point_precise`), bez sztucznego rysowania punktów dla `34` raportów powiatowych (`county_aggregate`).
- **Interaktywne filtrowanie i inspekcja 1:1:** filtry zakresu dat, gatunku obserwacji, pojedynczego powiatu oraz promienia od miasta startowego wraz z podglądem źródłowych rekordów 1:1 z tabel `reports.parquet` / `features.parquet`.

### Funkcjonalności w budowie / kolejce Sprintu 2–3:

- `[ ]` Podpięcie wytrenowanego modelu ML i wejścia `src/inference_features.py` do mapy prognoz (`[GRZ-16]`).
- `[ ]` Panel informacji o wyniku, pewności siedliskowej i jakości danych (`[GRZ-18]`).
- `[ ]` Ranking obszarów w zadanym promieniu (`[GRZ-21]`).

---

## 9. Ograniczenia badania, wnioski i planowane rozszerzenia

### 9.1. Zidentyfikowane ograniczenia

1. **Błąd selekcji (_selection bias_) i nierównomierne pokrycie przestrzenne:** `42,50%` obserwacji pochodzi z 3 powiatów (`0201`, `0214`, `0213`), a 2 powiaty (`0217`, `0262`) nie miały ani jednego raportu.
2. **Szum pomiarowy etykiety i brak pojedynczych gatunków:** wartości `szt./h` są szacowane przez zbieraczy (częste zaokrąglenia do `10, 15, 20, 30`), a **`55,17%` (`283 / 513`)** wpisów to kosze mieszane lub brak deklaracji gatunku (`NULL`), co uniemożliwia trenowanie osobnych modeli ML dla rzadkich gatunków (kurka `n=10`, maślak `n=11`, kania `n=17`).
3. **Przybliżenie punktowe pogody i niepełne pokrycie taksacyjne BDL:** pogoda ERA5-Land reprezentuje centroid powiatu (przybliżenie makroklimatyczne, a nie średnią powierzchniową lasów), a szczegółowy skład gatunkowy drzewostanu BDL dostępny jest w próbce dla `18 / 30` powiatów (`80` z `513` raportów ma `NULL` w cechach gatunkowych BDL).
4. **Korelacja obserwacyjna vs przyczynowość:** w danych obserwacyjnych jednego sezonu jesiennego zmienne pogodowe współwystępują z naturalnym cyklem fenologicznym (przejście wrzesień–październik).

### 9.2. Oddzielenie wykonanych funkcji od planowanych rozszerzeń (Post-MVP)

| Zrealizowane w MVP (stan obecny)                                                          | Planowane rozszerzenia (Post-MVP)                                          |
| ----------------------------------------------------------------------------------------- | -------------------------------------------------------------------------- |
| Automatyczny ETL raportów `grzyby.pl`, pogody Open-Meteo i cech BDL (`GRZ-07`–`10`)       | Cykliczne automatyczne odświeżanie i przyrostowe pobieranie prognoz pogody |
| Predykcja na poziomie powiatu (`TERYT 02`, 30 powiatów) bez fałszywej precyzji (`GRZ-08`) | Analiza i renderowanie w skali pojedynczych nadleśnictw / wydzieleń BDL    |
| Odległość w linii prostej (Haversine) i centroid powiatowy (`GRZ-04`, `GRZ-12`)           | Czas dojazdu drogowego (OSRM / routing) i dane radarowe IMGW w siatce 1 km |
| Model ogólny `"all"` + wskaźnik siedliskowy gatunków                                      | Dedykowane modele wielogatunkowe po zebraniu wieloletniej próby raportów   |
