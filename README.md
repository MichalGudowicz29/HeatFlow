<p align="center">
  <img src="assets/banner.png" alt="HeatFlow – mapa, która pokazuje, gdzie najlepiej postawić to, co planujesz w mieście" width="100%">
</p>

<p align="center">
  <a href="LICENSE"><img alt="Licencja MIT" src="https://img.shields.io/badge/licencja-MIT-5b6b6d"></a>
  <img alt="Python 3.11+" src="https://img.shields.io/badge/Python-3.11%2B-1f4e8c?logo=python&logoColor=white">
  <img alt="GIS: OpenStreetMap" src="https://img.shields.io/badge/GIS-OpenStreetMap-7ebc6f?logo=openstreetmap&logoColor=white">
  <img alt="Satelita: Landsat 8/9" src="https://img.shields.io/badge/satelita-Landsat%208%2F9-e67e22">
  <img alt="Metody: SPOTIS, TOPSIS, VIKOR" src="https://img.shields.io/badge/metody-SPOTIS%20%C2%B7%20TOPSIS%20%C2%B7%20VIKOR-d7191c">
  <img alt="Testy: 57 przechodzi" src="https://img.shields.io/badge/testy-57%20%E2%9C%93-1d6b45">
</p>

<p align="center">
  <img src="assets/award-forum-teleinformatyki.svg" alt="Wyróżnienie w Konkursie Młodych Mistrzów, XXXI Forum Teleinformatyki 2025" width="400">
  &nbsp;
  <img src="assets/publication-kes-2025.svg" alt="Publikacja naukowa KES 2025" width="400">
</p>

<p align="center">
  <b>Gdzie postawić stację roweru miejskiego? Gdzie nową ładowarkę? Gdzie miasto najbardziej potrzebuje zieleni?</b><br>
  HeatFlow łączy <b>mapy GIS</b> z <b>danymi satelitarnymi</b> i odpowiada jedną mapą: im cieplejszy kolor, tym lepsze miejsce.
</p>

<p align="center">
  <img src="assets/screenshots/hero-szczecin.png" alt="Mapa całego Szczecina: najlepsze miejsca na nowe stacje roweru miejskiego" width="100%">
</p>

## Mapa z ziemi i widok z kosmosu

Zwykłe mapy (GIS) wiedzą, **co stoi w mieście** — gdzie są osiedla, szkoły, parki i przystanki. Satelity widzą to, czego na zwykłej mapie nie ma: **jak miasto naprawdę nagrzewa się latem** (w Szczecinie między lasem a gęstą zabudową i betonem to niemal **10 °C różnicy**).

HeatFlow łączy oba światy w jednej analizie, dzięki czemu wskazuje miejsca, których same dane mapowe nie potrafią wykryć.

<p align="center">
  <img src="assets/gis-satelita-infografika.png" alt="Integracja danych GIS (OpenStreetMap) z obserwacjami satelitarnymi Landsat 8/9 w jednej mapie decyzji HeatFlow" width="100%">
</p>

<table>
  <tr>
    <td width="50%"><img src="assets/screenshots/przyklad-zielen-satelita.png" alt="Gdzie w Szczecinie najbardziej potrzebna jest nowa zieleń – połączenie temperatury powierzchni z satelity Landsat 8/9 oraz danych OpenStreetMap"></td>
    <td width="50%"><img src="assets/screenshots/przyklad-satelita-punkt.png" alt="Wyjaśnienie wyniku dla miejsca nr 1 na Gumieńcach: 36,1 °C z satelity oraz 985 budynków mieszkalnych i 603 m do parku z danych GIS"></td>
  </tr>
  <tr>
    <td><b>Gdzie najbardziej potrzebna jest nowa zieleń?</b><br>Mapa wskazuje osiedla, w których najwyższa letnia temperatura z satelity nakłada się na gęstą zabudowę, brak parków i bliskość szkół.</td>
    <td><b>Jedno wyjaśnienie dla każdego punktu</b><br>Kliknięcie w mapę pokazuje obok siebie wynik z kosmosu (<b>36,1 °C</b>) i dane z ulicy (<b>985</b> budynków, <b>603 m</b> do parku, <b>0 m</b> do szkoły).</td>
  </tr>
</table>

**Co to daje w praktyce?**

- **Walka z miejskimi wyspami ciepła:** precyzyjnie wskazujesz, gdzie nowe drzewa, parki kieszonkowe, tężnie czy zielone przystanki przyniosą mieszkańcom największą ulgę (*cieplej = wyższy priorytet*).
- **Komfortowe miejsca na co dzień:** szukasz chłodniejszych lokalizacji na nowy plac zabaw, trasę rekreacyjną czy mieszkanie blisko szkół i komunikacji (*chłodniej = lepiej*).
- **Decyzje oparte na faktach:** za każdą oceną stoją prawdziwe obserwacje z 58 letnich dni (Landsat 8/9, 2019–2026) połączone z aktualną mapą OpenStreetMap i własnymi plikami użytkownika.

Gotowy scenariusz [`zielen_satelita_szczecin.json`](examples/zielen_satelita_szczecin.json) otworzysz jednym kliknięciem w aplikacji. Szczegóły metodologiczne i weryfikację danych znajdziesz w [opisie warstwy satelitarnej](docs/lst.md).

## Jak to działa

Wybierasz obszar i ustalasz, co jest ważne — z danych mapowych, własnych plików albo warstwy satelitarnej. HeatFlow ocenia tysiące miejsc naraz i wskazuje 10 najlepszych lokalizacji.

**Plac zabaw na Pogodnie.** Zwiększamy wagę bliskości parków z 15% do 54%. HeatFlow od razu przelicza mapę i wskazuje nowe najlepsze miejsce.

<p align="center">
  <img src="assets/screenshots/zmiana-wagi.gif" alt="Po zwiększeniu wagi kryterium Parki miejsca bliżej parków na Pogodnie zyskują na mapie oceny." width="100%">
</p>

[Zobacz instrukcję krok po kroku](docs/instrukcja.md)

## Więcej przykładów

<table>
  <tr>
    <td width="50%"><img src="assets/screenshots/przyklad-ev-miasto.png" alt="Ładowarki samochodowe w całym Szczecinie"></td>
    <td width="50%"><img src="assets/screenshots/przyklad-osiedle.png" alt="Nowy plac zabaw na osiedlu Pogodno"></td>
  </tr>
  <tr>
    <td><b>Ładowarki samochodowe w całym mieście</b><br>Daleko od istniejących ładowarek, blisko głównych dróg i parkingów.</td>
    <td><b>Plac zabaw na jednym osiedlu</b><br>Można zbadać też mały fragment miasta, z dokładnością do ulicy.</td>
  </tr>
</table>

Każdy przykład to gotowy scenariusz z [`examples/`](examples/), który otwiera się jednym kliknięciem w aplikacji.

## Co jeszcze potrafi

- **Integracja GIS + dane satelitarne:** w jednej analizie łączysz obiekty z OpenStreetMap, własne pliki (GeoJSON / CSV) oraz letnią temperaturę powierzchni z satelitów Landsat 8/9.
- **Odległość pieszo**, liczona po chodnikach i ścieżkach, albo w linii prostej.
- **Wyjaśnienie wyniku:** po kliknięciu w dowolny punkt widać, które kryterium podniosło, a które obniżyło ocenę.
- **Czytelna mapa:** nazwy ulic i osiedli pozostają widoczne nad kolorami oceny, a paletę można zmienić jednym kliknięciem.
- **Ranking pod ręką:** 10 najlepszych miejsc jest od razu pod legendą, a skalę można przełączyć między wynikiem metody a pozycją w rankingu.
- **Pomijanie terenów** takich jak woda, lasy czy cmentarze.
- **Eksport** do GeoJSON, CSV i PNG oraz zapis całej analizy do pliku, żeby wrócić do niej później.
- **Działa lokalnie:** dane Szczecina (OSM + warstwa satelitarna) są na Twoim komputerze, a analiza całego miasta trwa kilka sekund.

## Dokumentacja

- [Instrukcja obsługi krok po kroku](docs/instrukcja.md), ze zrzutami ekranu
- [Metodyka i szczegóły techniczne](docs/metodyka.md): jak liczone są odległości, wagi i oceny
- [Temperatura powierzchni z Landsata](docs/lst.md): skąd dane, jak są liczone i sprawdzone

## Autorzy

<img src="assets/data-engine.png" alt="Koło naukowe Data Engine" width="180" align="right">

**Michał Gudowicz**, **Szymon Śniegowski**. Opieka naukowa: **dr hab. inż. Wojciech Sałabun**.
Koło naukowe **Data Engine**, Zachodniopomorski Uniwersytet Technologiczny w Szczecinie.

- Publikacja: Gudowicz M., Śniegowski S., Sałabun W., *An MCDA-based decision-making framework for
  evaluating virtual bike-sharing station locations with spatial data*, KES 2025.
- Wyróżnienie Komitetu Programowo-Organizacyjnego w Konkursie Młodych Mistrzów, Forum
  Teleinformatyki 2025.

## Wypróbuj u siebie

Potrzebny jest [uv](https://docs.astral.sh/uv/getting-started/installation/) (Python zainstaluje się sam).

```bash
git clone https://github.com/MichalGudowicz29/HeatFlow.git
cd HeatFlow
uv sync --extra importer
uv run heatflow import-region   # jednorazowo: dane Szczecina z OpenStreetMap (ok. 100 MB, ok. 1 min)
uv sync --extra importer --extra eo && uv run heatflow import-lst   # opcjonalnie: temperatura z Landsata (ok. 1–2 min)
uv run heatflow serve --port 5050   # otwórz http://127.0.0.1:5050
```

Gotowe przykłady są w pierwszym kroku aplikacji (przyciski **Przykład: …**). Własne analizy zapisuje się i otwiera przyciskami **Zapisz** i **Wczytaj**.

<sub>Kod na licencji [MIT](LICENSE). Dane mapy © współtwórcy OpenStreetMap, licencja ODbL. Dane Landsat: USGS (domena publiczna). Podkład mapy: Esri Light Gray Canvas.</sub>
