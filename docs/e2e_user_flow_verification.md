# Weryfikacja pełnego przepływu użytkownika i scenariuszy demonstracyjnych (`[GRZ-23]`)

Dokument zawiera krótką listę zweryfikowanych scenariuszy użytkownika (`S01–S10`), wyniki wykonania testów lokalnych oraz na wdrożonej instancji chmurowej **`https://grzybobranie.streamlit.app/`**, wykaz naprawionych przypadków brzegowych oraz samowystarczalną instrukcję przejścia głównego scenariusza bez udziału autora aplikacji.

---

## 1. Lista scenariuszy i wyniki ich wykonania (`Warunek #1`, `#2`, `#4`)

Automatyczny skrypt weryfikacyjny `python scripts/verify_user_flow_grz23.py` (zapisujący raport w [`data/processed/e2e_scenarios_report.json`](../data/processed/e2e_scenarios_report.json)) oraz przegląd na żywo pod adresem **`https://grzybobranie.streamlit.app/`** obejmują **10 scenariuszy**:

| ID | Scenariusz użytkownika | Środowisko | Wynik | Kluczowe zweryfikowane zachowanie i liczby |
| :--- | :--- | :--- | :---: | :--- |
| **S01** | **Scenariusz główny — domyślny start (`2025-10-19`, `ML_MODEL`, `all`, `Wrocław`, `160 km`)** | Lokalnie + Cloud | **ZALICZONY** | `30/30` dostępnych pow., max **`26.35 szt./h`** (`0261 m. Jelenia Góra`), średnia **`16.09 szt./h`**, `WYSYP`: **`9` pow.**, zgodność `1:1` z `.joblib`. |
| **S02** | **Wybór punktu startowego, promienia `60 km`, gatunku (`borowik_szlachetny`) i ranking `[GRZ-21]`** | Lokalnie + Cloud | **ZALICZONY** | Poprawne filtrowanie geodezyjne Haversine do centroidu powiatu (`EPSG:4326`), pozycje `#1, #2, ...` bez nawigacji drogowej. |
| **S03** | **Zmiana daty i horyzontu poza prekomputowany CSV (`2025-10-05`, `H=2`, `LIVE_PIPELINE`)** | Lokalnie + Cloud | **ZALICZONY** | Odcięcie `issued_at = 2025-10-03`, przeliczenie na żywo z `.joblib`, ostrzeżenie horyzontowe `[GRZ-17]` (`Macro-F1 = 0.3686 < 0.3918`), brak deklaracji lokalnej pewności statystycznej. |
| **S04** | **Brak danych pogodowych (`2025-08-11` niepełne 21d oraz `2025-11-08` poza archiwum)** | Lokalnie + Cloud | **ZALICZONY** | `0/30` dostępnych, `predicted_yield_pcs_per_h = NULL` (`NULL != 0.0`), szary kolor `#B4B4B0`, wszystkie powiaty na dole rankingu z pozycją `—` (nigdy `#1`). |
| **S05** | **Niewspierany gatunek (`unsupported_other`), brak BDL (`0218`) i `0` raportów (`0217`)** | Lokalnie + Cloud | **ZALICZONY** | Czytelne ostrzeżenie o niewspieranym gatunku (mnożnik neutralny `1.00x`), jawne komunikaty o braku taksacji BDL w `12/30` pow. i fallbacku dla `0217`. |
| **S06** | **Pusty filtr przestrzenny (`0201` poza promieniem `25 km` z Wrocławia oraz `0` raportów w `0217`)** | Lokalnie | **ZALICZONY** | `0 z 0 pow.` z czytelnym komunikatem o pustym filtrze przestrzennym (zamiast mylącego komunikatu o oknie 21d); w obserwacjach status `BRAK_DANYCH (NULL)`. |
| **S07** | **Brak pliku lub niekompletne dane (`brak predictions.csv` oraz niekompletny `data/processed/`)** | Lokalnie | **ZALICZONY** | Brak `predictions.csv` automatycznie przełącza mapę na `LIVE_PIPELINE` z identycznym wynikiem (`0201`); brak plików `processed` bezpiecznie przełącza aplikację na pakiet `demo` bez błędu krytycznego. |
| **S08** | **Nieaktualna prognoza (`STALE_ARCHIVE`) i odświeżanie (`refresh_demo_data.py`, `[GRZ-20]`)** | Lokalnie + Cloud | **ZALICZONY** | Wyraźny baner w UI informujący, że prognozy z sezonu `2025` (`max target_date = 2025-11-06`) są archiwalne, a nie „na dziś”; zmiana `mtime` pliku automatycznie odświeża cache Streamlit. |
| **S09** | **Zgodność kluczowych liczb w UI z zapisanymi artefaktami (`CSV` / `Parquet` / `JSON`)** | Lokalnie + Cloud | **ZALICZONY** | Zgodność `1:1`: `N = 513` (`Train = 386`, `Test = 127`), `Test MAE = 14.67 szt./h`, `RMSE = 22.29 szt./h`, `Spearman = +0.3662`, `Macro-F1 = 0.4518`, powiat `0201`: `101` rap. (`85` train + `16` test). |
| **S10** | **Kontrola tablicy symboli `app.py`, tryb regułowy i samodzielny przewodnik użytkownika** | Lokalnie + Cloud | **ZALICZONY** | Zero niezdefiniowanych zmiennych w `symtable`, spójny tryb `RULE_BASED_INDEX` oraz wbudowany w UI 4-krokowy przewodnik dla użytkownika. |

---

## 2. Wykryte i naprawione błędy oraz usprawnienia w ramach `[GRZ-23]` (`Warunek #3`)

1. **Obsługa pustego filtra przestrzennego (`pusty filtr` w `app.py`):**
   - *Przed poprawką:* gdy wybrany powiat leżał poza zadanym promieniem (np. `powiat bolesławiecki 0201` w odległości `105 km` od Wrocławia przy promieniu `25 km`), karty KPI wyświetlały komunikat `Wymagane pełne okno 21d` (jak przy braku pogody), a ostrzeżenie o pustym filtrze było widoczne dopiero pod mapą.
   - *Po poprawce:* dodano dedykowany baner ostrzegawczy nad kartami KPI oraz precyzyjne opisy kart (`BRAK W PROMIENIU` / `Zwiększ promień lub wybierz 'Wszystkie powiaty'`).
2. **Obsługa brakującego pliku `predictions.csv` vs archiwalnych prognoz (`STALE_ARCHIVE`):**
   - *Przed poprawką:* przy braku pliku `data/processed/predictions.csv` (`freshness_status = MISSING`) baner `STALE_ARCHIVE` nadal informował o „zapisanych wynikach z pliku CSV”, mimo że aplikacja przeszła na `LIVE_PIPELINE`.
   - *Po poprawce:* rozdzielono komunikat dla statusów `MISSING` / `INVALID_OR_EMPTY` (informacja o automatycznym przełączeniu na potok `.joblib` na żywo) od statusu `STALE_ARCHIVE`, a w `main()` dodano bezpieczny blok `try ... except FileNotFoundError` przełączający aplikację w tryb awaryjny `demo` zamiast surowego śladu błędu.
3. **Automatyczne przeładowanie cache po uruchomieniu `scripts/refresh_demo_data.py`:**
   - Dodano sygnaturę czasu modyfikacji plików `(mtime_ns, size)` do funkcji cache'ujących `predictions.csv` i `refresh_manifest.json` oraz przycisk *„Przeładuj dane z dysku”* w panelu bocznym.
4. **Czytelność kart KPI na mniejszych ekranach i spójność alertów (wykryte na `grzybobranie.streamlit.app`):**
   - Dodano reguły zawijania wierszy w `CUSTOM_CSS` dla `st.metric` (eliminujące ucinanie wartości typu `26....` przy szerokości `~1000 px` oraz mylącą strzałkę `↑` przy opisach tekstowych) i ujednolicono styl komunikatu o niewspieranym gatunku (`st.warning`).

---

## 3. Główny scenariusz demonstracji bez pomocy autora (`Warunek #5`)

Każdy uczestnik prezentacji lub recenzent otwierający adres **`https://grzybobranie.streamlit.app/`** (albo lokalnie `.\scripts\run_local_presentation.ps1`) może samodzielnie przejść główny scenariusz w **4 prostych krokach** (instrukcja jest również wbudowana bezpośrednio nad mapą w aplikacji):

1. **Krok 1 — Wybór daty i gatunku (lewy pasek boczny, sekcja 1 i 2):**
   - Pozostaw domyślny scenariusz **`Szczyt października (2025-10-19)`** lub przełącz na **`Wczesny październik (2025-10-05)`** (przeliczenie na żywo z modelu `.joblib`), a w polu *Gatunek grzyba* wybierz np. **`Borowik szlachetny`**.
2. **Krok 2 — Punkt startowy i promień wyprawy (sekcja 3 na pasku bocznym):**
   - Wybierz punkt odniesienia (np. **`Wrocław`**) i ustaw suwak *Promień od punktu [km]* na **`60 km`**, a następnie sprawdź zaktualizowaną mapę oraz tabelę **`Ranking obszarów w promieniu 60 km`** pod mapą (`#1`, `#2`, ...).
3. **Krok 3 — Objaśnienie koloru i jakości danych (`Panel informacji o wyniku` pod mapą):**
   - Wybierz dowolny powiat z listy rozwijanej pod mapą, aby odczytać dokładne znaczenie jego koloru `HEX`, okno pogodowe `21d` (`issued_at = t - 1`), profil leśny BDL, liczbę historycznych raportów z `grzyby.pl` oraz ograniczenia dokładności lokalizacji.
4. **Krok 4 — Sprawdzenie przypadków brzegowych i audytu `1:1`:**
   - W *Szybkim wyborze scenariusza* wybierz **`Niepełna historia 21d (2025-08-11)`** (wszystkie powiaty otrzymują status **`NIEDOSTĘPNY / NULL`** i trafiają na koniec rankingu z symbolem `—`), a w zakładce **`Weryfikacja zgodności mapy z bezpośrednim wywołaniem modelu (1:1)`** potwierdź zielony status zgodności modelu.
