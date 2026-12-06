# NeuroGuard AI

[![CI](https://github.com/sofiazabour/neuroguard-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/sofiazabour/neuroguard-ai/actions/workflows/ci.yml)

**Contrôle qualité des signaux EEG en temps quasi réel** — HABS Neuro-AI Hackathon 2026,
Track 03 *Real-Time Deployment*.

NeuroGuard AI signale, fenêtre par fenêtre (0,5 s), les portions d'un signal EEG
probablement contaminées par des artefacts **oculaires** (clignements, mouvements
des yeux), **musculaires** (mâchoire, déglutition) ou de **mouvement** (tête),
avant qu'un système en aval (reconnaissance d'émotions, mesure d'attention…)
ne les interprète comme de l'activité cérébrale.

> Le détecteur repose sur des **règles transparentes calibrées individuellement**
> (pas de réseau de neurones entraîné) et ne nettoie pas le signal : il *signale*
> des candidats artefacts.

![Chronologie P001](docs/figures/timeline_P001_day-1.png)

## Démarrage rapide

Python **3.12**.

```bash
git clone https://github.com/sofiazabour/neuroguard-ai.git
cd neuroguard-ai
python3.12 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements-app.txt     # requirements.txt suffit sans dashboard
python -m unittest discover -s tests -v           # 12 tests sur EEG synthétique
python process.py --data sample --out out/run1    # détection + évaluation + figures (P001 inclus)
streamlit run app_live.py                          # dashboard live
python stream_engine.py --speed 1                  # replay temps réel dans le terminal
```

Windows : `py -3.12 -m venv .venv` puis `.venv\Scripts\Activate.ps1`.

## Fonctionnement

```
BDF HABS ──► stream_engine : fenêtres de 0,5 s livrées dans l'ordre (uniquement le passé)
                │
                ▼
        neuroguard_detector.features   P2P frontal, puissance 0,5–8 Hz frontale,
                │                      puissance 30–90 Hz temporale, line-length, P2P global
                ▼
        calibration individuelle       médiane de chaque caractéristique sur le repos initial
                │                      (aucune alerte pendant cette phase)
                ▼
        règles (ratios / référence)    oculaire : P2P frontal ≥ 2,5× et basse fréq. ≥ 2×
                │                      musculaire : haute fréq. temporale ≥ 3× et line-length ≥ 1,8×
                │                      mouvement : P2P global ≥ 3× (ni oculaire ni musculaire)
                ▼
     process.py (CSV, HABS)   ·   app_live.py (dashboard)   ·   evaluate.py (figures)
```

| Fichier | Rôle |
| --- | --- |
| [`stream_engine.py`](stream_engine.py) | Lecture BDF, replay causal fenêtre par fenêtre, cadencé (`speed`) ou non |
| [`neuroguard_detector.py`](neuroguard_detector.py) | Caractéristiques, calibration, règles (seuils dans `DEFAULT_THRESHOLDS`) |
| [`process.py`](process.py) | Point d'entrée HABS : tous les enregistrements → CSV, `run.json`, évaluation |
| [`evaluate.py`](evaluate.py) | Taux d'alertes par tâche, détection par événement, compromis, baseline, figures (appelé par `process.py`, relançable seul) |
| [`app_live.py`](app_live.py) | Dashboard Streamlit : signaux, alerte courante, historique, latence |
| [`config.toml`](config.toml) | `dataset_variant`, `max_recordings`, `window_s` |
| [`tests/`](tests/test_neuroguard.py) | Règles, causalité, cadence, pipeline complet, configuration |
| [`legacy/`](legacy/) | Prototypes précédents (Fp1 seul, porte alpha, smoke test alpha) |

`process.py` et le dashboard utilisent **le même code** (`stream_engine.stream`) :
les résultats offline sont identiques à ceux du replay temps réel.

### Sorties de `process.py`

| Fichier | Contenu |
| --- | --- |
| `artifact_windows.csv` | Une ligne par fenêtre : participant, enregistrement (`P001_day-1`), phase, tâche du protocole, caractéristiques, ratios, alertes, latence |
| `calibration.csv` | Référence de repos par enregistrement |
| `task_intervals.csv` | Intervalles des consignes (début, fin) de chaque enregistrement |
| `task_interval_summary.csv` | Taux d'alertes par enregistrement et tâche (phase de détection) |
| `run.json` | Configuration, seuils, entrées, latence (médiane, p95, max), versions, commit |
| `evaluation/` | `summary.json` (chiffres clés), `task_alert_rates.csv`, `task_detection.csv`, `recording_dispersion.csv`, `detection_delays.csv`, `recording_quality.csv`, `sensitivity_sweep.csv`, `baseline_sweep.csv`, `figures/` |

L'unité d'analyse est l'**enregistrement** : certains participants ont une session `day-2`,
calibrée séparément avec ses propres métadonnées.

## Évaluation : ce qu'on mesure (et ce qu'on ne mesure pas)

Le dataset fournit des **consignes** (« clignez des yeux pendant 5 s »), pas
d'annotation fenêtre par fenêtre. On rapporte donc un **accord avec le protocole** :

- **taux d'alertes par tâche** : part des fenêtres de 0,5 s d'une tâche avec l'alerte attendue ;
- **détection par événement** : l'alerte attendue apparaît-elle au moins une fois pendant la tâche ?
- **alertes au repos** : mesurées sur le **repos final**, jamais utilisé pour la calibration ;
- **dispersion entre enregistrements** : médiane et quartiles de ces taux sur l'ensemble des
  enregistrements (`recording_dispersion.csv`, figure `recording_dispersion.png`) ;
- **délai de détection** : temps entre le début de la consigne et la fin de la première fenêtre
  portant l'alerte attendue, c'est-à-dire le moment où l'alerte est émise
  (`detection_delays.csv`, figure `detection_delay.png`). Il inclut le temps de réaction du
  participant à la consigne : la part due au système est au plus une fenêtre (0,5 s) ;
- **enregistrements à vérifier** : `recording_quality.csv` signale les enregistrements avec
  beaucoup d'alertes au repos final (≥ 50 % ou valeur aberrante) ou sans aucune alerte attendue,
  souvent signe d'un canal défectueux. Ce sont des pistes d'inspection, pas des exclusions ;
- **courbe de compromis** : tous les seuils multipliés par 0,5 à 2, pour montrer le compromis
  sensibilité / fausses alertes au lieu d'un seul point optimisé ;
- **baseline** : la règle classique non personnalisée (P2P frontal ≥ seuil fixe en µV,
  50 à 600 µV), comparée sur la même courbe.

Ce ne sont **ni une accuracy ni une sensibilité clinique** : un participant ne
cligne pas dans chaque fenêtre de la tâche « blink », et cligne aussi pendant le
repos « yeux ouverts » (visible sur la figure ci-dessus). Les seuils ont été fixés
a priori et ne sont pas optimisés sur ces résultats.

### Résultats actuels (P001, échantillon inclus)

| Indicateur | Valeur |
| --- | --- |
| Fenêtres analysées / en phase de détection | 426 / 183 étiquetées |
| Tâches avec l'alerte attendue au moins une fois | 6 / 7 (pas de « movement » pendant la rotation de tête) |
| Fenêtres « blink » avec alerte oculaire | 30 % |
| Fenêtres « jaw clenching » avec alerte musculaire | 89 % |
| Fenêtres de tâches d'artefacts avec une alerte | **58 %**, contre 45 % pour un seuil fixe de 200 µV au même taux d'alertes au repos (baseline) |
| Fenêtres du repos final avec une alerte | 18,5 % (en partie de vrais clignements spontanés) |
| Délai entre le début de la consigne et la première alerte attendue | médiane 2,2 s sur les 6 tâches détectées (0,5 s pour le clignement), temps de réaction inclus |
| Latence de calcul par fenêtre | médiane 0,47 ms, p95 0,52 ms (budget : 500 ms) |

![Taux par tâche](docs/figures/task_alert_rates.png)
![Compromis](docs/figures/sensitivity_sweep.png)

**Limites observées :** les mouvements de tête déclenchent surtout l'alerte
oculaire (électrodes frontales), la règle « movement » est trop restrictive ;
la dérive lente du signal augmente les alertes oculaires en fin d'enregistrement.

## Données complètes (222 enregistrements `task-artefact`)

**Option 1 — plateforme HABS (rien à télécharger).** Le dataset complet est monté
dans `/data` : fusionner dans `main`, puis *Actions → HABS → Run workflow*. Le run
traite tous les enregistrements (`max_recordings = 300`) et renvoie `out/` avec
l'évaluation et les figures.

**Option 2 — en local.** L'accès est personnel et doit être approuvé par HABS sur
[Hugging Face](https://huggingface.co/datasets/HABSteam/multimodal-eeg-emotion).
Seuls les enregistrements `task-artefact` (≈ 45 Mo chacun) sont nécessaires :

```bash
python -m pip install huggingface_hub
hf auth login
hf download HABSteam/multimodal-eeg-emotion --repo-type dataset --local-dir ./data --include "CURATED/*/*_task-artefact_*" "CURATED/*/*_metadata.json"
python process.py --data data --out out/all
```

Pour un premier essai sur quelques participants, remplacer `CURATED/*/` par
`CURATED/P00*/` dans les deux motifs. `data/` et `out/` sont ignorés par Git.

## HABS et CI

À chaque push, la **CI** lance les tests et le pipeline complet sur `sample/`
(détection, évaluation, figures) et conserve les résultats 7 jours. Le workflow **HABS** (manuel, branche `main`
uniquement) exécute `process(data_dir, out_dir)` sur la plateforme : voir
[docs/SETUP.md](docs/SETUP.md) et [HABS.md](HABS.md).

## Suite

1. Évaluer sur les 222 enregistrements (dispersion, délais et enregistrements à vérifier sont
   calculés automatiquement par `process.py`).
2. Choisir les seuils sur une partie des participants et rapporter sur les autres.
3. Détrendre chaque fenêtre et ajouter une règle de mouvement fondée sur la topographie.
4. Mesurer l'effet du filtrage des fenêtres signalées sur une tâche en aval.

Documentation : [dataset](DATASET.md) · [configuration et accès](docs/SETUP.md) ·
[notebooks HABS](starting_notebooks/README.md) · [guidelines](docs/Hackathon_Guidelines.pdf).
