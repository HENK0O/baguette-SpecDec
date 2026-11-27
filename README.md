# baguette-SpecDec

Décodage spéculatif pour [Baguette](https://github.com/HENK0O/baguette), avec une interface locale pour comparer le débit, la latence et les textes générés.

Le modèle vérifie plusieurs propositions ensemble pour réduire le nombre de passages nécessaires à la génération. Deux méthodes sont disponibles :

| Mode | Propositions | État actuel |
| --- | --- | --- |
| **Automatique** | Suites retrouvées dans le prompt ou le texte généré, sans petit modèle | Gains mesurés sur la copie et les répétitions ; repli classique si aucune suite utile n'est disponible. |
| **Brouillon entraîné** | Petit modèle nano utilisant le même tokenizer que Baguette | Expérimental : le brouillon actuel reste plus lent que Baguette seul sur les essais réalisés. |

La qualité des réponses reste celle de Baguette. Le projet mesure une accélération, sans modifier les poids du modèle.

## Démarrage

Python **3.9 ou plus récent** et un checkpoint Baguette sont nécessaires. Le code de Baguette, les poids et les données restent à l'extérieur de ce dépôt.

Les exemples supposent cette organisation :

```text
Code/
├── LLM/                      # dépôt Baguette
│   ├── model.py
│   ├── baguette-123m-sft.pt   # checkpoint de poids exporté
│   └── tokenizer.json
└── baguette-SpecDec/
```

Depuis `baguette-SpecDec` :

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/web_ui.py --baguette-source ../LLM
```

Ouvrir [localhost:8765](http://127.0.0.1:8765/). Pour un premier essai, garder **Automatique**, un bloc de **8 tokens**, puis choisir **Exemple de copie → Comparer**. Le bouton **Documentation** explique les réglages et les mesures.

Le serveur choisit MPS, CUDA ou CPU selon la machine. Sur MPS, une courte préparation des blocs précède le message « Interface prête ». Le brouillon nano est chargé uniquement lorsqu'il est sélectionné.

Pour utiliser d'autres fichiers :

```bash
python scripts/web_ui.py \
  --baguette-source /chemin/vers/Baguette \
  --target-checkpoint /chemin/vers/modele.pt \
  --tokenizer /chemin/vers/tokenizer.json
```

Arrêter le serveur avec `Ctrl+C`. Si le port est déjà utilisé, fermer l'ancienne instance ou choisir `--port 8766`. Toutes les options sont accessibles avec `--help`.

## Comment le décodage a été accéléré

Le mode **Automatique** utilise le *Prompt Lookup Decoding*. Il indexe les suites du prompt et de la réponse. Quand le texte en cours correspond à un passage déjà vu, Baguette vérifie plusieurs tokens proposés dans un même appel et réutilise le cache d'attention.

1. **Récupérer une autre suite après un écart.** Si la première proposition diffère du token choisi par Baguette, le moteur ajoute ce token confirmé à sa recherche. Il peut ainsi retrouver un autre passage qui donne une suite exploitable.
2. **Vérifier le bloc en une opération en greedy.** Le GPU calcule les tokens les plus probables pour toutes les positions du bloc. Le programme récupère ces choix en une fois, puis s'arrête au premier désaccord.
3. **Regrouper les filtres en échantillonnage.** Sur une suite fiable, la température, le top-k et le top-p sont appliqués ensemble aux positions du bloc. Le moteur tire ensuite les tokens dans l'ordre et s'arrête au premier écart. Cette étape conserve l'ordre des tirages aléatoires.

En **greedy**, le moteur peut lancer la vérification par bloc dès que le premier token correspond. Le deuxième contrôle se fait dans le bloc et économise un appel séparé à Baguette. Après un rejet, le moteur reprend les deux contrôles jusqu'à un bloc entièrement accepté. En échantillonnage, il faut deux blocs entièrement acceptés pour passer à un seul contrôle préalable.

## Résultats mesurés

Les **24 essais greedy sur Apple M5** comparent Baguette seul et deux versions de SpecDec avec les mêmes poids et le même cache. Les blocs sont limités à 8 tokens. Chaque sortie est identique token par token dans ces essais. Les chiffres sont des médianes de trois rapports de débit mesurés dans le même processus.

| Cas | Passages cible, seul → précédent → nouveau | Débit / Baguette seul | Débit / moteur précédent |
| --- | ---: | ---: | ---: |
| Copie bibliothèque | 64 → 11 → 9 | **5,34×** | **1,19×** |
| CSV répété | 64 → 15 → 12 | **4,15×** | **1,35×** |
| Copie train | 64 → 23 → 19 | 2,85× | 1,06× |
| Organisation Python | 64 → 64 → 63 | 0,94× | 1,01× |

La copie et les répétitions donnent les gains les plus nets. Le moteur fait moins d'appels sur les huit prompts testés, mais le débit dépend aussi du coût des blocs. L'explication de la pluie est légèrement plus lente que le moteur précédent sur ces mesures, et le prompt Python reste sous le débit de Baguette seul.

Le protocole, les mesures brutes et la commande de reproduction sont dans le [rapport sur la vérification greedy](bench_reports/greedy-first-match-mps-20261127.md). Le [rapport précédent](bench_reports/lookup-blocks-mps-20261127.md) contient les 84 comparaisons sur la vérification par blocs, dont les essais en échantillonnage.

## Organisation

```text
specdec/        Moteurs de génération, sampling et cache d'attention
scripts/        Interface locale, benchmarks et entraînement
web/            Interface HTML, CSS et JavaScript
configs/        Exemple de grille d'expériences
tests/         Tests unitaires et intégration avec Baguette
bench_reports/  Rapports et résultats bruts
docs/          Fonctionnement, commandes et développement
```

- [Fonctionnement du décodage](docs/decoding.md)
- [Benchmarks et entraînement du brouillon](docs/experiments.md)
- [Développement et vérifications](docs/development.md)

Le cache nécessite actuellement un modèle Baguette avec `hybrid=False`. Les couches DeltaNet ne sont pas encore prises en charge par le moteur avec cache.

## Développement

```bash
python -m pip install -r requirements-dev.txt
ruff check .
ruff format --check .
BAGUETTE_SOURCE=../LLM python -m unittest discover -s tests -v
```

Les tests couvrent les acceptations, les rejets, les tokens de fin, les tirages et le cache. Aucun checkpoint n'est nécessaire : les tests d'intégration construisent de petits modèles depuis le code Baguette. GitHub Actions lance ces vérifications sur CPU.
