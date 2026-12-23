# Microstrip R and L Solver
Volume Integral Equation-solver voor de per-lengte-eenheid weerstand R(f) en
inductie L(f) van een koperen microstrip-lijn.

## Installatie, werkend op python 3.12
```powershell
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Commando's voor de output
```powershell
python -m pytest -v
python -m scripts.example
python -m scripts.convergence
python -m scripts.study_b
python -m scripts.study_b_getallen > results/b_getallen.txt
python -m scripts.study_c > results/c_getallen.txt
```

## Deelvraag a
De eerste drie commando's testen, demonstreren en valideren de basisoplosser voor de homogene koperen microstrip-lijn (met cosinus-clustering van het rooster en semi-analytische integratie: analytisch in x', 10-punts Gauss-Legendre in y' en q x q-kwadratuur over de waarnemingscel):

- `pytest -v`: voert de geautomatiseerde tests uit die de correctheid van de solver controleren (onder meer de integratie, matrixeigenschappen en fysische limieten). De optie `-v` toont het resultaat per afzonderlijke test.
- `example.py`: draait een voorbeeldberekening met de basisoplosser op de referentiegeometrie en toont de berekende weerstand R en inductantie L ter illustratie van de werking.
- `convergence.py`: voert de convergentiestudie uit voor de referentiegeometrie (w = 4 µm, t = 2 µm, h = 3 µm) bij f = 10 GHz, zowel voor de kwadratuurorde als voor het rooster (van 4 x 3 tot 36 x 22 cellen). Het script drukt de waarden voor R en L, de relatieve verschillen en de rekentijden af en maakt de convergentiefiguur (`convergence.png`).

## Deelvraag b
`study_b.py` maakt de figuren (map `results/`). `study_b_getallen.py` drukt de afgeleide getallen af waarop de tabellen en waarden in het verslag gebaseerd zijn, het commando hierboven bewaart ze in `results/b_getallen.txt`.
De parameters staan bovenaan `study_b.py` en kunnen eenvoudig worden aangepast. Specifieke onderdelen kunnen worden uitgevoerd door ze in het `main`-blok onderaan in of uit commentaar te zetten. Alle onderdelen die nodig zijn voor de resultaten staan standaard aan.
De roostercontroles (`mesh_check`, `skin_check`, `refinement_check`, `square_mesh_check`) staan standaard in commentaar, omdat ze enkel de gekozen parameters controleren en geen directe bijdrage leveren aan de resultaten.

## Deelvraag c
`study_c.py` onderzoekt de invloed van een barrièrelaag (TaN, Ta of Ru) op R, L en de stroomdichtheid. Het script maakt de figuren (map `results/`) en drukt de bijhorende getallen en controles af, het commando hierboven bewaart die in `results/c_getallen.txt`.
De geometrie, het rooster en de geleidbaarheid van TaN staan bovenaan `study_c.py`. De configuraties (`CONFIGS`), de laagdikte (`D_REF`) en de linermaterialen (`LINERS`) staan verder in het script, bij de figuren. Specifieke onderdelen kunnen worden uitgevoerd door ze in het `main`-blok onderaan in of uit commentaar te zetten. Alle onderdelen staan standaard aan.

Figuren:
- `fig_configs`: extra weerstand en L(f) voor een laag onderaan, bovenaan en damascene (`c_configs.png`)
- `fig_current`: stroomdichtheid bij 100 GHz per configuratie (`c_current.png`)
- `fig_thickness`: extra weerstand als functie van de laagdikte (`c_thickness.png`)
- `fig_liners`: vergelijking van TaN, Ta en Ru (`c_liners.png`)

Controles waarvan de resultaten in het verslag staan:
- `check_fallback`: een laag met de geleidbaarheid van koper geeft de DC-weerstand van de homogene strip
- `check_dc_parallel`: de DC-weerstand komt overeen met koper en laag in parallel
- `check_hf`: vergelijking met de analytische oppervlakte-impedantie bij 100 GHz
- `check_convergence`: verfijning van het rooster in de laag en in het koper

Uitbreiding van de solver: `make_layered_mesh` (in `src/geometry.py`) maakt een rooster waarvan de celranden de grens tussen koper en laag volgen, en geeft een masker terug dat aanduidt welke cellen in de laag liggen. Daarmee krijgt elke cel een eigen geleidbaarheid, die via `sigma` aan `solve_rl` wordt doorgegeven. Zonder deze uitbreiding rekent de solver standaard met homogeen koper.

## Auteurs
Groep 5: Conings Noah, Delalleau Vince, Van Wezemael Gus
