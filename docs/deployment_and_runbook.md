# Instrukcja wdrożenia na Streamlit Community Cloud oraz lokalnego uruchomienia awaryjnego (`[GRZ-19]`)

Dokument opisuje kompletną specyfikację uruchomieniową aplikacji **„Gdzie na grzyby?”**, procedurę wdrożenia i weryfikacji po restarcie na hostingu **Streamlit Community Cloud** (`share.streamlit.io`), architekturę pamięci i cache'owania zasobów, obsługę sekretów poza publicznym kodem oraz **lokalną procedurę awaryjną na prezentację (Plan B)**.

---

## 1. Adres aplikacji i procedura wdrożenia na Streamlit Community Cloud (`Warunek #1`)

### 1.1. Zapisany adres wdrożonej aplikacji
| Parametr | Wartość |
| :--- | :--- |
| **Platforma docelowa** | Streamlit Community Cloud (`https://share.streamlit.io/`) |
| **Repozytorium GitHub** | `Ahuke/Grzybobranie` |
| **Gałąź produkcyjna** | `main` |
| **Główny plik wejściowy (`Main file path`)** | `app.py` |
| **Wersja Pythona (`Python version`)** | `3.12` *(ustawiana w Advanced settings)* |
| **Zapisany publiczny adres URL** | **`https://grzybobranie.streamlit.app/`** |

### 1.2. Krok po kroku: jak wdrożyć i przetestować restart kontenera (5 minut)
1. Zaloguj się kontem GitHub na stronie **https://share.streamlit.io/** i kliknij przycisk **Create app** $\rightarrow$ **Deploy a public app from GitHub**.
2. Wypełnij pola formularza:
   - **Repository:** `Ahuke/Grzybobranie`
   - **Branch:** `main`
   - **Main file path:** `app.py`
   - **App URL (optional):** np. `gdzie-na-grzyby-ds`
3. Kliknij **Advanced settings...**:
   - Wybierz **Python version:** **`3.12`**.
   - W polu **Secrets** wklej opcjonalną konfigurację na wzór pliku `.streamlit/secrets.toml.example` (patrz Sekcja 4; aplikacja nie wymaga żadnych płatnych kluczy API do działania).
4. Kliknij **Deploy!** — budowanie kontenera i instalacja pakietów z `requirements.txt` trwa ok. 60–90 sekund.
5. **Obowiązkowy test uruchomienia po restarcie (`Warunek #1`):**
   - Po załadowaniu mapy kliknij w prawym dolnym rogu **Manage app** $\rightarrow$ menu **`⋮`** $\rightarrow$ **Reboot app**.
   - Po restarcie sprawdź, czy:
     1. domyślnie otwiera się widok **`[ML] Mapa prognoz modelu Random Forest`** (`is_demo = False`),
     2. zmiana daty docelowej (np. `2025-10-19` $\rightarrow$ `2025-10-05`) oraz horyzontu (`+1` $\rightarrow$ `+2 dni`) natychmiast odświeża mapę i panel jakości `[GRZ-18]`,
     3. zakładka *Weryfikacja zgodności mapy z bezpośrednim wywołaniem modelu (1:1)* pokazuje zielony status **`ZGODNOŚĆ 1:1 POTWIERDZONA`**.
6. Po wdrożeniu wklej uzyskany adres URL w powyższej tabeli (Sekcja 1.1), w `README.md` oraz opcjonalnie jako `APP_PUBLIC_URL = "https://..."` w **App settings $\rightarrow$ Secrets**.

---

## 2. Plik wejściowy, zależności, artefakty i budżet pamięci (`Warunek #2`)

### 2.1. Plik wejściowy i zależności (`requirements.txt`)
- **Punkt wejścia:** `app.py` w katalogu głównym repozytorium (wszystkie ścieżki w `src/config.py` są wyliczane relatywnie do `ROOT_DIR = Path(__file__).resolve().parent.parent` — brak jakichkolwiek zahardkodowanych ścieżek systemowych typu `C:\Users\...`).
- **Konfiguracja serwera:** `.streamlit/config.toml` definiuje paletę kolorystyczną oraz `fastReruns = true` (bez sztywnego `headless = false` ani wymuszania portu, dzięki czemu działa bezkonfliktowo zarówno w kontenerze Linuksowym Streamlit Cloud, jak i lokalnie na Windows/macOS).
- **Kluczowe pakiety runtime (`requirements.txt`):**
  - `streamlit>=1.38.0`, `pydeck>=0.9.0` — interfejs webowy i mapa wektorowa WebGL (darmowy podkład *CARTO Positron*),
  - `pandas>=2.2.0`, `numpy>=1.26.0`, `pyarrow>=16.0.0` — obsługa tabel `.parquet` i `.csv`,
  - `scikit-learn>=1.5.0`, `joblib>=1.4.0` — wczytywanie i wykonywanie potoków ML.

### 2.2. Wymagane artefakty wersjonowane w repozytorium Git
Wszystkie poniższe artefakty są jawnie odblokowane w `.gitignore` i ważą łącznie jedynie **`3.60 MB`** (całe katalogi `data/` + `models/` w Git zajmują **`4.94 MB`**):

| Ścieżka w repozytorium | Rozmiar | Rola w aplikacji |
| :--- | ---: | :--- |
| `models/rf_yield_pipeline.joblib` | ~777 KB | Główny potok regresyjny Random Forest (`yield_pcs_per_h` `[szt./h]`, `[GRZ-14]`) |
| `models/rf_abundance_pipeline.joblib` | ~797 KB | Pomocniczy potok klasyfikacyjny Random Forest (`BRAK` / `SREDNIO` / `WYSYP`) |
| `models/model_metadata.json` | ~15 KB | Metadane treningu, zakresów dat i wyników modelu |
| `data/processed/predictions.csv` | ~886 KB | Prekomputowane predykcje ML dla 30 powiatów i 6 wariantów gatunkowych (`4500` wierszy, `[GRZ-16]`) |
| `data/processed/areas.geojson` | ~137 KB | Granice 30 powiatów woj. dolnośląskiego (`EPSG:4326`, GUGiK PRG + BDL) |
| `data/processed/features.parquet` | ~97 KB | Zbiór analityczny Point-in-Time (`N = 513` zwalidowanych raportów, `[GRZ-10]`) |
| `data/processed/weather_daily.parquet` | ~87 KB | Szereg dobowy ERA5-Land dla 30 powiatów (`2910` wierszy, okno `21d` do `[GRZ-15]`) |
| `data/processed/weather.csv` | ~176 KB | Tabela pogody dobowej zgodna z kontraktem CSV |
| `data/processed/forest_features.parquet` | ~8 KB | Statyczne cechy siedliskowe BDL dla 30 powiatów (`[GRZ-08]`) |
| `data/processed/reports.parquet` i `reports_spatial.parquet` | ~75 KB | Zbiór raportów z `grzyby.pl` ze złączeniem przestrzennym (`[GRZ-07]`, `[GRZ-12]`) |
| `data/processed/heldout_error_analysis.json` | ~26 KB | Wyniki ewaluacji testowej Out-of-Time i analiza błędów (`[GRZ-17]`, `[GRZ-18]`) |
| `data/sample/bdl_stands_sample_ds.geojson` | ~353 KB | Opcjonalna warstwa wektorowa `N = 105` wydzieleń leśnych BDL (`[GRZ-05]`) |
| `data/demo/*` | ~160 KB | Izolowana próbka demonstracyjna UI ze Sprintu 1 (`is_demo = True`, `[GRZ-02]`) |

### 2.3. Sprawdzenie zużycia pamięci RAM i kompatybilności modeli
- Zmierzone przez `scripts/verify_deployment_readiness.py` (`tracemalloc`) **szczytowe zużycie sterty Pythona podczas zimnego startu i wyliczenia prognoz wynosi `~13 MB`**, a całkowity narzut procesu Streamlit z bibliotekami `pandas`/`scikit-learn` mieści się w przedziale **`180–230 MB RSS`** — czyli ponad **4-krotnie poniżej darmowego limitu `1 GB RAM`** na Streamlit Community Cloud.
- **Zabezpieczenie cross-OS / cross-version dla `.joblib`:** funkcja `load_saved_model_pipelines()` w `src/prediction_service.py` ładuje gotowe pliki `.joblib` z dysku, a w razie niezgodności binarnej wersji `scikit-learn` pomiędzy środowiskiem Windows a Linuksem w chmurze posiada bezpieczny, jednorazowy fallback odtwarzający identyczny potok w pamięci (`@lru_cache`).

---

## 3. Gwarancja braku scrapingu i treningu przy odświeżeniu strony (`Warunek #3`)

Aplikacja uruchomieniowa jest całkowicie oddzielona od skryptów pozyskiwania danych i trenowania modelu:
1. **Zero scrapingu i zapytań HTTP z backendu:** żaden moduł ładowany przez `app.py` (`src/config.py`, `src/data_loader.py`, `src/geo_utils.py`, `src/inference_features.py`, `src/prediction_service.py`, `src/model_pipeline.py`) **nie importuje** `requests` ani żadnego skryptu z katalogu `scripts/`. Jest to automatycznie egzekwowane testem statycznym AST w `src/deployment_check.py` oraz `tests/test_smoke.py`.
2. **Zero treningu przy odświeżeniu strony (F5) i zmianie filtrów:**
   - Pakiety danych w `app.py` są objęte dekoratorem `@st.cache_resource` (`get_cached_real_observations_bundle()`, `get_cached_precomputed_predictions()`, `get_cached_audit_samples()`, `get_cached_demo_bundle()`).
   - Potoki `.joblib` i słowniki referencyjne w `src/prediction_service.py` są objęte `@lru_cache`.
   - Dla domyślnego zakresu dat (`2025-10-13 .. 2025-11-06`, `H = 1`) aplikacja odczytuje gotowe predykcje z `data/processed/predictions.csv`, a dla dowolnej innej daty lub horyzontu `H = 2, 3` wykonuje wyłącznie szybkie wnioskowanie `pipeline.predict(...)` (~15–30 ms dla 30 powiatów).

---

## 4. Konfiguracja sekretów poza publicznym kodem (`Warunek #4`)

1. **Pliki sekretów są wykluczone z Git:** w `.gitignore` znajdują się reguły ignorujące `.env`, `.env.*` oraz `.streamlit/secrets.toml` (potwierdzone automatycznym testem higieny repozytorium).
2. **W repozytorium znajdują się wyłącznie puste szablony:**
   - `.streamlit/secrets.toml.example` — wzór do wklejenia w panelu *Streamlit Community Cloud $\rightarrow$ App settings $\rightarrow$ Secrets*,
   - `.env.example` — wzór do lokalnego pliku `.env`.
3. **Bezpieczny odczyt `get_app_setting()` (`src/config.py`):**
   - Sprawdza kolejno zmienne środowiskowe `os.environ`, następnie `st.secrets` (bez rzucania błędu, gdy plik `.streamlit/secrets.toml` nie istnieje), a na końcu bezpieczną wartość domyślną (`GRZYBY_DATA_ENV = "ml_forecast"`, `GRZYBY_REGION_TERYT = "02"`).
   - Klucze wrażliwe (`GRZYBY_SESSION_COOKIE`, `MAPBOX_API_KEY`) znajdują się na liście `SENSITIVE_SECRET_KEYS` i nigdy nie są wyświetlane w interfejsie.

---

## 5. Lokalna instrukcja awaryjnego uruchomienia na prezentację — Plan B (`Warunek #5`)

W razie problemów z siecią na sali prezentacyjnej, awarii zewnętrznego hostingu lub uśpienia kontenera chmurowego przygotowano **niezależny tryb lokalny**, który uruchamia pełną aplikację z dysku w kilka sekund.

### Wariant A — Uruchomienie jednym poleceniem (Windows PowerShell — zalecane na prezentację)
Otwórz terminal PowerShell w katalogu głównym repozytorium i uruchom:
```powershell
.\scripts\run_local_presentation.ps1
```
Skrypt automatycznie:
1. sprawdzi (lub utworzy) środowisko `.venv`,
2. uruchomi szybki audyt artefaktów i restartu (`scripts/verify_deployment_readiness.py`),
3. ustawi domyślny widok produkcyjny `GRZYBY_DATA_ENV=ml_forecast` i otworzy aplikację pod adresem **`http://localhost:8501`**.

### Wariant B — Ręczne uruchomienie krok po kroku (Windows / macOS / Linux)

**Windows (PowerShell):**
```powershell
.\.venv\Scripts\Activate.ps1
python scripts/verify_deployment_readiness.py
streamlit run app.py --server.port 8501
```

**macOS / Linux (bash / zsh):**
```bash
source .venv/bin/activate
python scripts/verify_deployment_readiness.py
GRZYBY_DATA_ENV=ml_forecast streamlit run app.py --server.port 8501
```

### Zachowanie w trybie 100% offline (całkowity brak internetu na sali)
- **Wszystkie obliczenia, tabele, ranking powiatów, panel jakości `[GRZ-18]`, audyt 1:1 z modelem oraz poligony GeoJSON 30 powiatów i 105 wydzieleń BDL ładują się lokalnie z dysku i działają bez internetu.**
- Jedynym elementem pobieranym przez przeglądarkę z zewnątrz są jasnoszare kafelki tła drogowego *CARTO Positron* — nawet bez dostępu do sieci warstwa wektorowa kolorowych poligonów powiatów Dolnego Śląska, legenda, interaktywne dymki `tooltip` po najechaniu kursorem oraz wszystkie wykresy/tabele pozostają w pełni czytelne i interaktywne.

### Checklista kontrolna 10 minut przed prezentacją
- [ ] Otwórz publiczny link wdrożonej aplikacji na *Streamlit Community Cloud* (wybudź kontener, jeśli spał po nieaktywności).
- [ ] Równolegle w tle uruchom lokalnie `.\scripts\run_local_presentation.ps1` i zostaw otwartą sąsiednią kartę przeglądarki na `http://localhost:8501` jako gorący zapas (*hot standby*).
- [ ] Sprawdź przełączenie między scenariuszami na pasku bocznym:
  1. `Szczyt października (2025-10-19)` — prognoza ML z pełnymi danymi i panelem objaśnienia wyniku `[GRZ-18]`,
  2. `Wczesny październik (2025-10-05)` — przeliczenie na żywo z potoku `.joblib`,
  3. `Niepełna historia 21d (2025-08-11)` — demonstracja oznaczania powiatów jako `NIEDOSTĘPNY (NULL)`,
  4. wybór `Inny / niewspierany gatunek` — demonstracja czytelnego komunikatu o niewspieranym gatunku.
