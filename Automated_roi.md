
Cel: rozszerzenie istniejącego mechanizmu wykrywania unikalnych klatek o rozpoznawanie i wycinanie obszaru prezentacji (ROI).


1. Założenia architektoniczne

Najważniejsza decyzja: nie zastępujemy istniejącego algorytmu wykrywania unikalnych klatek.

Rozszerzamy go o etap normalizacji obrazu, wykonywany przed porównywaniem klatek.

Docelowy przepływ:

VIDEO
  |
  v
FFmpeg / dekodowanie klatek
  |
  +-------------------------+
  |                         |
  v                         v
Analiza ROI             Analiza audio
  |                         |
  v                         v
Profile układu        faster-whisper
  |
  v
ROI timeline
  |
  v
Normalizacja obrazu
  |
  v
ISTNIEJĄCY ALGORYTM
wykrywania unikalnych klatek
  |
  v
Wybór najlepszego kadru
  |
  v
JPEG + metadane


Analiza ROI powinna działać niezależnie od transkrypcji.

Rozdzielamy dwa tryby przetwarzania:

screen_recording — nagrania Zoom/Teams, prostokątne ROI.
live_camera — nagrania kamerą, czworokątne ROI z korekcją perspektywy.

Oba tryby powinny zwracać obraz w takiej samej postaci, aby istniejący detektor unikalnych klatek nie musiał znać źródła nagrania.

2. Etap 0 — Audyt obecnego mechanizmu

To pierwsze zadanie dla agenta implementującego.

Powinien zidentyfikować w feature/mvp:

Miejsce dekodowania wideo i próbkowania klatek.
Funkcje odpowiedzialne za porównywanie obrazów.
Mechanizm tolerowania kursora i dynamicznych fragmentów.
Sposób przechowywania ostatnio zaakceptowanych klatek.
Mechanizm zapisywania JPEG.
Powiązanie klatek z czasem nagrania.
Konfigurację algorytmu.
Istniejące testy.

Wynik etapu: krótka mapa przepływu danych z rzeczywistymi nazwami funkcji i plików.

Agent powinien również uruchomić obecne testy oraz zachować przykładowe wyniki działania algorytmu.

To będzie punkt odniesienia dla kolejnych etapów.

Kryterium akceptacji

Obecny mechanizm działa bez modyfikacji, a agent potrafi wskazać miejsce, w którym można podmienić pełną klatkę na obraz po normalizacji ROI.

3. Etap 1 — Wspólny model ROI

Najpierw tworzymy interfejs niezależny od rodzaju nagrania.

Proponowany model:

@dataclass
class ROIResult:
    timestamp: float
    status: str
    roi_type: str
    coordinates: list
    confidence: float
    layout_id: str | None
    source: str


Dopuszczalne statusy:

presentation — wykryto prezentację.
no_presentation — brak prezentacji.
unknown — nie udało się wiarygodnie określić stanu.

Typy ROI:

rectangle
quadrilateral

Przykład dla Teams:

{
  "timestamp": 125.0,
  "status": "presentation",
  "roi_type": "rectangle",
  "coordinates": [0.05, 0.08, 0.90, 0.84],
  "confidence": 0.94,
  "layout_id": "teams_standard",
  "source": "automatic"
}


Dla prostokąta przyjmujemy współrzędne znormalizowane (x, y, width, height).

Dla czworokąta przyjmujemy cztery punkty w ustalonej kolejności: lewy górny, prawy górny, prawy dolny, lewy dolny. Wybór jednostek należy zapisać jawnie w kontrakcie; proponuję współrzędne znormalizowane również tutaj.

Dodatkowo potrzebujemy historii ROI:

@dataclass
class ROISegment:
    start: float
    end: float
    roi: ROIResult


Jeden film może zawierać wiele segmentów.

Ważna decyzja

Nie zakładamy jednego ROI dla całego nagrania.

Otwarcie chatu, zmiana układu uczestników lub przełączenie na pełny ekran mogą zmienić geometrię prezentacji.

Kryterium akceptacji

Można zapisać i odczytać historię ROI w JSON oraz zastosować wskazane ROI do dowolnej klatki.

4. Etap 2 — Normalizacja klatek

Implementujemy wspólny komponent:

normalize_frame(
    frame,
    roi: ROIResult
) -> np.ndarray


Dla rectangle:

cropped = frame[y1:y2, x1:x2]


Dla quadrilateral:

matrix = cv2.getPerspectiveTransform(
    source_points,
    destination_points
)

normalized = cv2.warpPerspective(
    frame,
    matrix,
    output_size
)


Obraz wynikowy powinien mieć przewidywalną rozdzielczość.

Proponuję zachować proporcje oryginalnego ROI, z ograniczeniem maksymalnej długości boku. Nie należy rozciągać każdego obrazu do 16:9.

To szczególnie ważne przy udostępnianiu aplikacji lub dokumentów zamiast klasycznych slajdów.

Integracja z obecnym detektorem

W pierwszej kolejności warto wdrożyć tryb:

pełna klatka
    |
    v
ręcznie ustalony ROI
    |
    v
normalizacja
    |
    v
obecny detektor


Pozwala to oddzielić błędy normalizacji od błędów automatycznego wykrywania ROI.

Trzeba również zweryfikować, czy obecny algorytm wymaga stałego rozmiaru obrazów. Jeżeli tak, normalizacja musi zapewnić wspólną przestrzeń porównania.

Kryterium akceptacji

Zmiana położenia lub rozmiaru tego samego slajdu nie powoduje utworzenia nowej unikalnej klatki po jego prawidłowej normalizacji.

5. Etap 3 — Automatyczne ROI dla Teams/Zoom

To główny etap implementacyjny.

Proponuję podzielić go na cztery niezależne zadania.

3A. Wybieranie klatek reprezentatywnych

Nie trzeba analizować całego wideo w pełnej rozdzielczości.

Wykorzystujemy istniejący mechanizm próbkowania, ale wybieramy również klatki rozłożone w czasie.

Przykładowo:

30–60 klatek z całego nagrania,
klatki reprezentujące różne stany obrazu,
dodatkowe klatki wokół wykrytych zmian.

Ważne: do wyznaczenia ROI nie należy wykorzystywać wyłącznie już wykrytych unikalnych klatek. Zmiana układu Teams może wpływać na działanie obecnego detektora.

Dlatego analiza ROI powinna mieć dostęp również do surowych próbek.

3B. Mapa zmian obrazu

Obliczamy różnice między reprezentatywnymi klatkami.

OpenCV:

diff = cv2.absdiff(frame_a, frame_b)
gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)

_, mask = cv2.threshold(
    gray, 25, 255, cv2.THRESH_BINARY
)


Następnie łączymy informacje z wielu porównań.

Szukamy obszaru, który:

zajmuje istotną część kadru,
zmienia zawartość pomiędzy slajdami,
ma względnie stabilne granice,
nie jest wyłącznie dynamicznym obszarem kamery.

Mapa zmian dostarcza jednak tylko wskazówki.

Nie powinna bezpośrednio określać końcowego prostokąta.

Przykładowo dwa slajdy mogą mieć identyczne tło, a różnić się tylko tekstem w środku.

3C. Wykrywanie granic

Tworzymy kandydatów ROI na podstawie:

krawędzi Canny,
linii Hougha,
prostokątnych konturów,
mapy zmian obrazu,
wielkości i położenia obszaru.

Każdemu kandydatowi przypisujemy wynik punktowy.

Przykładowo:

score = (
    w1 * boundary_score +
    w2 * temporal_score +
    w3 * geometry_score +
    w4 * stability_score
)


Wagi należy dobrać eksperymentalnie.

Trzeba uważać na przypadki, w których prezentacja zawiera własne ramki, wykresy lub prostokątne elementy.

Algorytm nie powinien automatycznie wybierać największego prostokąta znalezionego na obrazie.

3D. Profile geometryczne

Dodajemy opcjonalne profile:

layouts/
    teams_standard.json
    teams_chat_open.json
    zoom_standard.json
    zoom_chat_open.json


Każdy profil opisuje:

nazwę układu,
oczekiwaną geometrię ROI,
tolerancje,
opcjonalne cechy otoczenia prezentacji.

Profile są wskazówkami, nie sztywnymi współrzędnymi.

Przykładowy profil:

{
  "name": "teams_chat_open",
  "roi_type": "rectangle",
  "expected_roi": [0.04, 0.08, 0.70, 0.84],
  "position_tolerance": 0.08,
  "scale_tolerance": 0.15
}


Wszystkie wartości są przykładowe, a nie zmierzone dla Teams.

Nie proponuję zaczynać od rozpoznawania interfejsu przez dopasowywanie całych obrazów. Jest to wrażliwe na wersję aplikacji, motyw i skalowanie.

Kryterium akceptacji etapu 3

Automatyczny detektor potrafi wyznaczyć ROI na kilku nagraniach Teams i Zoom, również wtedy, gdy prezentacja nie zajmuje całego kadru.

Dla przypadków niejednoznacznych zwraca unknown, zamiast wymuszać błędne przycięcie.

6. Etap 4 — Obsługa zmian układu

Przykładowy przebieg nagrania:

00:00–01:10  no_presentation
01:10–08:30  teams_standard
08:30–10:15  teams_chat_open
10:15–19:45  teams_standard
19:45–20:00  no_presentation


System powinien wykrywać zmianę geometrii prezentacji, niezależnie od tego, czy zmienił się sam slajd.

Implementujemy:

Porównanie ROI między kolejnymi próbkami.
Wykrywanie zmian pozycji i rozmiaru.
Grupowanie podobnych układów.
Stabilizację decyzji w czasie.
Zapisywanie segmentów ROI.

Do porównania prostokątów można wykorzystać Intersection over Union (IoU).

Warto wprowadzić histerezę: pojedynczy nietypowy kadr nie powinien natychmiast zmieniać aktywnego profilu.

Istotne: przy zmianie ROI nie należy automatycznie resetować historii unikalnych slajdów.

Najpierw normalizujemy obraz, a dopiero potem sprawdzamy, czy faktycznie zmieniła się prezentacja.

7. Etap 5 — Rozpoznawanie braku prezentacji

To funkcjonalność szczególnie istotna w opisanym przez Ciebie przypadku.

Obecnie algorytm wykrywa 11 unikalnych obrazów, mimo że nagranie zawiera 6 właściwych slajdów.

Część dodatkowych detekcji pochodzi z ekranów spotkania i zmian interfejsu.

Wprowadzamy stan:

status = "no_presentation"


Dla takich przedziałów nie generujemy nowych slajdów.

Należy jednak odróżnić brak prezentacji od udostępnionego ekranu, na którym akurat wyświetlane jest okno aplikacji.

Dlatego proponuję trzy stany:

presentation
no_presentation
unknown


Przy niskiej pewności lepiej zachować możliwość ponownej analizy niż odrzucać materiał.

Kryterium akceptacji

Ekran dołączania do spotkania, zakończenia i widok samych uczestników nie trafiają do końcowego zbioru slajdów.

8. Etap 6 — Wybór najlepszego kadru slajdu

Ten etap można wdrożyć niezależnie od automatycznej detekcji ROI.

Obecny algorytm identyfikuje moment pojawienia się nowego obrazu.

Nowy mechanizm powinien wybierać najlepszy kadr z czasu, przez który ten obraz był wyświetlany.

Kryteria:

ostrość,
stabilność,
brak animacji przejścia,
brak powiadomień,
możliwie duża powierzchnia prezentacji,
brak chwilowych zasłonięć.

Proponowany kontrakt:

select_best_frame(
    frames: list[np.ndarray],
    roi_history: list[ROISegment]
) -> np.ndarray


Warto również rozważyć medianę pikselową kilku wyrównanych klatek.

Może ona ograniczyć wpływ ruchomego kursora.

Nie należy jednak stosować mediany automatycznie do slajdów zawierających animacje lub wideo.

9. Etap 7 — Oddzielna obsługa prezentacji na żywo

Dla nagrań kamerą proponuję odrębny moduł.

Nie próbowałbym na początku wykorzystywać pełnego mechanizmu Teams/Zoom.

7A. Ręczne wskazanie rogów — pierwsza wersja

Użytkownik wybiera reprezentatywną klatkę i wskazuje cztery rogi prezentacji.

System zapisuje:

{
  "roi_type": "quadrilateral",
  "corners": [
    [0.10, 0.20],
    [0.90, 0.15],
    [0.88, 0.85],
    [0.12, 0.90]
  ],
  "source": "manual"
}


Współrzędne są znormalizowane.

Na tej podstawie wykonujemy korekcję perspektywy.

Przy nieruchomej kamerze jedna kalibracja może wystarczyć dla całego nagrania.

7B. Automatyczne wykrywanie ekranu

Kolejnym krokiem będzie wykrywanie czworokątów na podstawie:

krawędzi,
konturów,
długich linii,
stabilności geometrycznej,
zmian zawartości ekranu.

Trzeba uwzględnić niestatyczne tło, ruch osób oraz zmienne oświetlenie.

7C. Śledzenie narożników

Jeśli kamera się przemieszcza, potrzebne będzie aktualizowanie ROI.

Możliwe mechanizmy:

optical flow,
dopasowanie punktów charakterystycznych,
ponowna detekcja granic ekranu.

W przypadku utraty śledzenia system powinien oznaczyć fragment jako unknown i umożliwić kolejną kalibrację.

Nie należy automatycznie stosować starego ROI po wyraźnej zmianie położenia kamery.

10. Kolejność implementacji

Proponuję realizację w osobnych, testowalnych zmianach.

Krok	Zakres	Rezultat
0	Audyt obecnego kodu	Mapa integracji
1	Model ROI	Wspólny interfejs
2	Normalizacja	Obsługa ręcznego ROI
3	Temporal ROI	Automatyczne wykrywanie
4	Profile Teams/Zoom	Dopasowanie układów
5	ROI timeline	Obsługa zmian układu
6	no_presentation	Eliminacja ekranów spotkania
7	Best frame	Lepsza jakość JPEG
8	Live manual ROI	Korekcja perspektywy
9	Live automatic ROI	Automatyzacja nagrań kamerą
10	Tracking	Obsługa ruchu kamery

Wdrożenie kroków 8–10 powinno pozostać niezależne od rozwoju obsługi Teams/Zoom.

11. Testy regresyjne

Przed implementacją agent powinien przygotować zestaw nagrań referencyjnych.

Proponowane przypadki:

Scenariusz	Oczekiwane zachowanie
Teams, standardowy układ	Poprawne prostokątne ROI
Teams, otwarcie chatu	Zmiana ROI bez nowego slajdu
Zoom, kamera obok prezentacji	Pominięcie kamery
Zoom, początek spotkania	no_presentation
Zoom, zakończenie	no_presentation
Prezentacja z animacjami	Brak nadmiernej liczby slajdów
Udostępnione okno aplikacji	Zachowanie proporcji
Live, nieruchoma kamera	Jedna korekcja perspektywy
Live, ruchoma kamera	Aktualizacja ROI lub unknown
Niska pewność detekcji	Bezpieczny fallback
Metryki

Warto mierzyć oddzielnie:

skuteczność detekcji obecności prezentacji,
zgodność wykrytego ROI z ręcznie oznaczonym obszarem (IoU),
liczbę fałszywych slajdów,
liczbę pominiętych rzeczywistych slajdów,
jakość końcowego przycięcia,
czas przetwarzania.

Dla Twojego przykładu celem funkcjonalnym byłoby przejście z 11 kandydatów do 6 właściwych slajdów, bez utraty żadnego z nich.

Nie traktowałbym jednak tego jednego nagrania jako wystarczającego testu jakości.

12. Ważne decyzje implementacyjne

Zachowanie kompatybilności: początkowo nowy moduł powinien być opcjonalny.

Przykładowa konfiguracja:

roi:
  enabled: true
  mode: auto
  recording_type: screen_recording

  detection:
    sample_interval: 10
    confidence_threshold: 0.80

  fallback:
    strategy: manual

  output:
    save_metadata: true
    save_original_frame: false


To proponowany format, który należy dopasować do istniejącej konfiguracji projektu.

Przy roi.enabled: false obecny pipeline powinien działać dokładnie jak dotychczas.

Dwa przebiegi analizy: rekomenduję najpierw rozpoznanie ROI na reprezentatywnych klatkach, a potem właściwe wykrywanie unikalnych slajdów na obrazach znormalizowanych. Pozwala to wykorzystać informacje z późniejszych fragmentów nagrania do wyznaczenia poprawnego ROI we wcześniejszych fragmentach.

Wydajność: nie ma potrzeby tworzenia wszystkich pełnych JPEG na dysku. Warto wykorzystywać zmniejszone obrazy do analizy ROI, a oryginalną rozdzielczość do końcowego eksportu.

Metadane: dla każdego wyniku zapisujemy czas, ROI, profil, poziom pewności i metodę ustalenia obszaru. Umożliwi to ponowne wygenerowanie obrazów po poprawieniu ROI.

13. Instrukcja dla agenta implementującego

Poniższy tekst można bezpośrednio przekazać agentowi mającemu dostęp do repozytorium.

Pracujesz na repozytorium VitoGrab/Lectures2Notes, branch feature/mvp.

Twoim zadaniem jest etapowe rozszerzenie obecnego mechanizmu wykrywania unikalnych klatek o obsługę ROI.

Zachowaj istniejący algorytm porównywania obrazów i aktualny format wyników, chyba że zmiana jest niezbędna i uzasadniona.

Najpierw przeanalizuj rzeczywistą strukturę repozytorium. Zidentyfikuj funkcje odpowiedzialne za dekodowanie wideo, próbkowanie klatek, porównywanie obrazów i zapis wyników.

Następnie zaimplementuj:

Wspólny model ROI i historię ROI w czasie.
Normalizację obrazu dla prostokąta i czworokąta.
Integrację ręcznie zdefiniowanego ROI z istniejącym detektorem.
Automatyczne rozpoznawanie prostokątnego ROI dla Teams/Zoom na podstawie wielu klatek.
Pomocnicze profile geometryczne Teams/Zoom.
Obsługę zmian układu podczas nagrania.
Rozpoznawanie przedziałów bez prezentacji.
Wybór najlepszego kadru danego slajdu.
Osobny tryb prezentacji na żywo z ręcznym wskazaniem czterech rogów.
Opcjonalne automatyczne wykrywanie i śledzenie czworokątnego ROI.

Każdy etap implementuj jako osobną, testowalną zmianę.

Nie dodawaj zależności od modeli AI, jeśli problem można rozwiązać z użyciem OpenCV.

Nie zmieniaj mechanizmu transkrypcji audio.

Zapewnij możliwość całkowitego wyłączenia nowego mechanizmu ROI.

Dla każdego etapu przedstaw zmodyfikowane pliki, uzasadnienie integracji, testy i potwierdzenie zgodności z wcześniejszym działaniem.

Nie implementuj całego rozwiązania jednocześnie. Zacznij od audytu i integracji ręcznego ROI.

Podsumowanie architektury

Docelowo Lectures2Notes powinien posiadać trzy niezależne komponenty:

1. ROI Detection — ustala, co jest prezentacją i gdzie znajduje się na obrazie.

2. Frame Normalization — wycina lub prostuje prezentację, niezależnie od sposobu nagrania.

3. Unique Frame Detection — istniejący mechanizm wybierający unikalne obrazy.

Takie rozdzielenie umożliwi rozwijanie obsługi Teams/Zoom i prezentacji na żywo bez ingerowania w algorytm, który już dobrze działa.

Najważniejszy pierwszy krok implementacyjny to ręczne ROI wraz z normalizacją przed porównywaniem klatek. Dopiero po jego sprawdzeniu warto dodawać automatyczne rozpoznawanie geometrii.

Plan jest gotowy jako specyfikacja architektoniczna, ale nie jako zweryfikowana analiza konkretnych plików feature/mvp.