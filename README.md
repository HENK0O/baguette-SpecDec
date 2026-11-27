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

Après deux blocs acceptés en entier, le moteur passe de deux contrôles préalables à un. Il revient à deux après un rejet. Sur du texte libre, le gain dépend des suites réutilisables présentes dans le prompt ou apparues pendant la génération.

## Résultats mesurés

Les **84 comparaisons sur Apple M5** utilisent le même checkpoint Baguette SFT 123 M et le même cache. Les deux versions spéculatives utilisent des blocs d'au plus 8 tokens. Chaque sortie est identique token par token à celle de Baguette seul dans ces essais. Les chiffres sont des médianes de trois rapports de débit mesurés dans le même processus.

| Cas | Mode | Tokens au plus | Vitesse / Baguette seul | Vitesse / moteur précédent |
| --- | --- | ---: | ---: | ---: |
| Copie bibliothèque | Greedy | 64 | **4,49×** | **1,29×** |
| CSV répété | Greedy | 64 | **3,87×** | **1,08×** |
| Copie train | Échantillonnage | 64 | **2,37×** | 1,02× |
| Organisation Python | Échantillonnage | 128 | 0,81× | 0,77× |

La version actuelle dépasse Baguette seul en débit médian sur **21 des 28 combinaisons de prompt et de mode**. Les gains sont les plus nets sur la copie et les répétitions. Face à la version précédente, le gain se concentre sur certains cas greedy. L'échantillonnage reste proche de l'ancienne version en médiane, avec des ralentissements sur plusieurs prompts.

Le protocole, les résultats complets et la commande de reproduction sont dans le [rapport du 27 novembre](bench_reports/lookup-blocks-mps-20261127.md). Les mesures précédentes restent dans l'[index des rapports](bench_reports/README.md).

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
