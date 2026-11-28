# Temperatura powierzchni z Landsata (LST)

Kryterium **„Temperatura powierzchni latem”** pokazuje, które miejsca w mieście nagrzewają się
w słoneczne letnie przedpołudnie bardziej, a które mniej od typowego miejsca w tym mieście.
Dane pochodzą z satelitów Landsat 8 i 9 (USGS, Collection 2 Level-2, pasmo ST_B10).

```bash
uv sync --extra importer --extra eo
uv run heatflow import-region     # jeśli regionu jeszcze nie ma
uv run heatflow import-lst        # ok. 1–2 min: wyszukanie scen, pobranie okien miasta, kompozyt
```

Warstwa trafia do katalogu regionu (`lst.npz`, `lst.json`). Kryterium jest wtedy dostępne
przy dodawaniu kryterium w grupie **Dane satelitarne → Temperatura powierzchni latem**
(osobno od **Danych GIS**, czyli obiektów OSM i własnych plików).

## Co dokładnie jest liczone

1. **Sceny.** Katalog STAC (Microsoft Planetary Computer): Landsat 8/9 z czerwca–sierpnia
   od 2019 r., tylko kategoria **Tier 1** (dokładność geometryczna RMSE ≤ 12 m — sceny Tier 2
   nie nadają się do kompozytu piksel-do-piksela), obejmujące cały region, jedna na dzień
   (sąsiednie rzędy WRS to ten sam przelot), w dominującym układzie UTM. Dla Szczecina: 124 dni
   Tier 1 (z 142 letnich przelotów; 18 zachmurzonych scen Tier 2 odpada przed pobraniem).
2. **Okno miasta.** Pliki są w formacie COG, więc z każdej sceny pobieramy tylko kafelki
   z miastem (ok. 2% pliku). Siatka 30 m jest wyrównana do krawędzi pikseli sceny, dzięki czemu
   piksele trafiają na siebie 1:1, bez przepróbkowania.
3. **Przeliczenie na °C.** `°C = DN · 0,00341802 + 149 − 273,15`; wartość 0 oznacza brak danych.
4. **Maska.**
   - stała: woda z OSM i pas 30 m (1 piksel) przy brzegu wody. Termika widzi natywnie ok. 100 m,
     więc bezpośredni piksel brzegowy silnie miesza ląd z wodą (na dachach budynków w pasie 0–30 m
     od wody w Szczecinie zaniżenie wynosi ok. 2,8 °C, a przy dużych akwenach ok. 3,3 °C). Bufor
     30 m usuwa najsilniejszy efekt brzegowy bez tworzenia rozległych luk wokół małych stawów
     i wzdłuż Odry;
   - zmienna: QA_PIXEL bity 0–5 (wypełnienie, brzeg chmury, cirrus, chmura, cień, śnieg).
     Bit „czysto” nie wystarcza, bo bywa zapalony razem z cieniem.
5. **Anomalia dnia.** Temperatura powierzchni zależy od pogody: mediana miasta waha się między
   dniami o ponad 20 °C. Każdy piksel dostaje więc *anomalię*, czyli różnicę od mediany
   czystego lądu miasta tego samego dnia. Dni z mniej niż 30% czystego lądu pomijamy
   (w Szczecinie zostaje 56 dni).
6. **Kompozyt.** Mediana anomalii po dniach; piksel ważny przy co najmniej 10 obserwacjach.
   W aplikacji wartość jest pokazywana w °C jako *typowa temperatura miasta + anomalia*.
   Przesunięcie o stałą nie zmienia rankingu MCDA.

## Odczyt w punktach analizy

Każdy punkt siatki dostaje piksele, które leżą najbliżej niego: kwadrat *rozstaw × rozstaw*
wokół punktu, ale nie mniejszy niż 150 × 150 m (przy 150 m to ok. 5 × 5 = 25 pikseli). Wartość
punktu to **mediana** pikseli z obserwacjami, o ile spełniają oba warunki: jest ich co najmniej
połowa lądu mierzalnego komórki **i co najmniej 13 pikseli**.

Punkt nie ma pomiaru satelitarnego z dwóch powodów:
- **luka w produkcie USGS** na zachodnim skraju Szczecina (ok. 9,1% mierzalnego lądu miasta bez
  ważnego kompozytu);
- **za mało lądu mierzalnego w komórce** (< 13 pikseli) — dotyczy punktów tuż przy brzegu wody
  (woda + pas 30 m) lub na samym skraju granicy miasta.

Udział punktów bez pomiaru zależy od rozstawu siatki: przy rozstawie 150 m w przykładzie nowej
zieleni dla całego Szczecina dotyczy ok. 12% punktów (895 z 7221: ok. 8% przez lukę USGS i ok.
4% przy brzegu wody i granicy), a przy rozstawie automatycznym (400 m) spada do ok. 8%.

Punkty bez pomiaru dostają **wartość neutralną**, czyli **medianę zmierzonych punktów analizowanego
obszaru** (albo typową temperaturę regionu, gdy żaden punkt w obszarze nie ma pomiaru). Dzięki
temu — również przy analizie jednego gorącego osiedla albo chłodnego terenu przy lesie — braki
nigdy nie wychodzą poza zakres `[min, max]` obszaru i nie są ani nagradzane, ani karane. Aplikacja
ostrzega o ich liczbie, w popupie oznacza wartość znakiem „≈”, a eksport (GeoJSON i CSV) ma kolumnę
`<kryterium>_brak_danych`.

## Weryfikacja (Szczecin, lato 2019–2026)

| test | wynik |
|---|---|
| kolejność klas OSM (anomalia) | las −3,3 < park −2,0 < zabudowa mieszkaniowa +3,6 < przemysł +6,1 °C |
| powtarzalność: kompozyt z lat 2019–2022 vs 2023–2026 | r = 0,97, typowa różnica 0,49 °C |
| pojedyncza scena: temperatura powierzchni vs powietrza (ERA5, 2 lipca 2025) | ląd 37,6 °C, powietrze 30,1 °C: powierzchnia w słońcu jest cieplejsza od powietrza |
| zgodność siatki z każdą sceną | przesunięcie okna to całkowita liczba pikseli we wszystkich scenach z katalogu |

## Ograniczenia

- To temperatura **powierzchni** (dachy, asfalt, korony drzew), nie powietrza.
- Przeloty ok. 10:00 UTC: obraz letniego przedpołudnia, nie nocnej wyspy ciepła.
- Natywna rozdzielczość termiki to ok. 100 m. Przy rozstawie siatki poniżej 150 m sąsiednie
  punkty dzielą dane, więc różnice między nimi nie są niezależnymi pomiarami.
- Pas 30 m (1 piksel) przy wodzie (obejmujący też małe stawy i rowy) jest niemierzalny: punkt
  przy brzegu dostaje temperaturę lądu położonego dalej niż 30 m od wody, a jeśli w jego komórce
  zostaje mniej niż 13 mierzalnych pikseli, otrzymuje wartość neutralną. W pasie 30–60 m od
  dużych akwenów (np. Odra, Jezioro Dąbie) temperatura może być lekko zaniżona przez mieszanie
  piksela termicznego 100 m z wodą (ok. 1,7 °C na dachach bezpośrednio przy dużym akwenie).
- Wartości są względne dla regionu i nie służą do porównywania miast.

Źródło: USGS, *Landsat 8–9 Collection 2 Level-2 Science Product Guide*; dostęp przez
Microsoft Planetary Computer (kolekcja `landsat-c2-l2`). Dane Landsat są w domenie publicznej.
