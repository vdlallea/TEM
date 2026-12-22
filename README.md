# Microstrip R and L Solver
Volume Integral Equation-solver voor de per-lengte-eenheid weerstand R(f) en
inductie L(f) van een koperen microstrip-lijn.

## Installatie, werkend op python 3.12
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

## Commando's voor de output
python -m pytest -v
python -m scripts.example
python -m scripts.convergence
python -m scripts.study_b
python -m scripts.study_b_getallen > results/b_getallen.txt

## Deelvraag b
`study_b.py` maakt de figuren (map `results/`). `study_b_getallen.py` drukt de afgeleide getallen af waarop de tabellen en waarden in het verslag gebaseerd zijn, het commando hierboven bewaart ze in `results/b_getallen.txt`.
De parameters staan bovenaan `study_b.py` en kunnen eenvoudig worden aangepast. Specifieke onderdelen kunnen worden uitgevoerd door ze in het `main`-blok onderaan in of uit commentaar te zetten. Alle onderdelen die nodig zijn voor de resultaten staan standaard aan.
De roostercontroles (`mesh_check`, `skin_check`, `refinement_check`, `square_mesh_check`) staan standaard in commentaar, omdat ze enkel de gekozen parameters controleren en geen directe bijdrage leveren aan de resultaten.

## Auteurs
Groep 5: Conings Noah, Delalleau Vince, Van Wezemael Gus
