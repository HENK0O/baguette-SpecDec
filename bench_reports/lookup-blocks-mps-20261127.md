# Vérification par blocs et recherche de suites alternatives

Mesures du 27 novembre 2026 sur Apple M5, macOS 27.3, MPS et PyTorch 2.8.0. Le modèle est Baguette SFT 123 M en FP32. Les trois méthodes utilisent le même checkpoint, le même tokenizer, les mêmes paramètres de génération et le cache d'attention.

## Résultats

Les 84 comparaisons produisent les mêmes tokens pour les trois méthodes. Chaque cellule ci-dessous est la médiane de trois rapports de débit appariés. La version précédente correspond au commit `1573964` du dépôt.

| Prompt | Limite de tokens | Mode | Nouveau / Baguette seul | Nouveau / précédent |
| --- | ---: | --- | ---: | ---: |
| Bonjour, je suis | 64 | Échantillonnage | 1,008× | 0,933× |
| Bonjour, je suis | 64 | Greedy | 1,198× | 1,115× |
| Explication de la pluie | 64 | Échantillonnage | 1,260× | 1,076× |
| Explication de la pluie | 64 | Greedy | 1,421× | 1,002× |
| Organisation Python | 64 | Échantillonnage | 0,930× | 0,974× |
| Organisation Python | 64 | Greedy | 0,935× | 0,705× |
| Copie vélo | 64 | Échantillonnage | 0,889× | 0,730× |
| Copie vélo | 64 | Greedy | 1,261× | 0,977× |
| Copie bibliothèque | 64 | Échantillonnage | 1,463× | 0,987× |
| Copie bibliothèque | 64 | Greedy | 4,493× | 1,289× |
| Code répété | 64 | Échantillonnage | 1,454× | 0,872× |
| Code répété | 64 | Greedy | 2,558× | 0,999× |
| CSV répété | 64 | Échantillonnage | 1,622× | 0,988× |
| CSV répété | 64 | Greedy | 3,871× | 1,083× |
| Bonjour, je suis | 128 | Échantillonnage | 0,910× | 1,630× |
| Bonjour, je suis | 128 | Greedy | 1,128× | 0,999× |
| Explication de la pluie | 128 | Échantillonnage | 1,143× | 1,022× |
| Explication de la pluie | 128 | Greedy | 1,591× | 1,103× |
| Organisation Python | 128 | Échantillonnage | 0,811× | 0,767× |
| Organisation Python | 128 | Greedy | 1,086× | 0,926× |
| Idées de repas | 96 | Échantillonnage | 1,024× | 0,983× |
| Idées de repas | 96 | Greedy | 0,960× | 1,135× |
| Liste ou tuple | 96 | Échantillonnage | 1,084× | 0,970× |
| Liste ou tuple | 96 | Greedy | 1,228× | 0,883× |
| Copie train | 64 | Échantillonnage | 2,370× | 1,021× |
| Copie train | 64 | Greedy | 2,440× | 0,927× |
| Horaires du marché | 64 | Échantillonnage | 1,111× | 1,082× |
| Horaires du marché | 64 | Greedy | 0,994× | 1,095× |

Le moteur a vérifié **8 blocs** provenant d'une seconde recherche après le choix du premier token. Il économise un appel à Baguette dans cinq essais par rapport à la version précédente. Les 79 autres essais font le même nombre d'appels.

La nouvelle version dépasse Baguette seul sur 11 des 14 cas greedy et 10 des 14 cas en échantillonnage selon le débit médian. La copie bibliothèque en greedy reste à 11 appels pour 64 tokens dans les deux versions spéculatives. Les trois essais gagnent en débit face à l'ancien moteur sur ce prompt, avec un gain médian de 29 %. La copie train en échantillonnage dépasse la référence sur les trois graines. Face à l'ancien moteur, son gain médian de 2 % reste dans la variation observée. Les cas autour de 1× et en dessous figurent dans le tableau.

## Changements

- Le premier token choisi par la cible peut servir à retrouver une autre occurrence dans l'index du texte. La suite trouvée suit le même chemin de vérification que les autres propositions. Le compteur `redirected_blocks` indique les vérifications lancées après cette recherche. Les statistiques d'acceptation d'un tel bloc incluent son premier token, déjà confirmé.
- En greedy, un argmax vectorisé et un transfert suffisent pour récupérer les choix sur la fin du bloc. Le moteur émet le préfixe confirmé et la correction éventuelle, puis ignore les positions suivantes.
- En échantillonnage, le moteur prépare les distributions ensemble quand le contrôle préalable est réduit et qu'il reste au moins trois positions à vérifier. Chaque tirage reste effectué dans l'ordre, sans avancer le générateur après un rejet.

### Coût de la validation seule

Sur un tenseur MPS de 7 lignes de 16 384 logits aléatoires en FP32, l'argmax par position puis lecture scalaire prend **2,432 ms** en médiane. L'argmax par bloc suivi d'une seule lecture prend **0,324 ms**. Le filtrage et les tirages passent de **13,834 à 10,301 ms** quand seuls les filtres sont regroupés. Ces mesures couvrent les sept positions d'un bloc entièrement accepté, hors passage dans le modèle. Elles proviennent de 24 paires en alternance après trois paires d'échauffement. Les variantes renvoient les mêmes choix pour chaque paire avec la même graine. En génération complète, le filtrage groupé peut calculer des lignes qui seront ignorées après un rejet.

## Protocole

- 14 configurations de prompt et de longueur, deux modes et trois graines (0, 1, 42). En greedy, les graines servent de répétitions.
- Blocs de 8 pour les deux versions spéculatives, température 0,5, top-k 20, top-p 0,95 pour l'échantillonnage. La référence produit un token à la fois avec le même cache.
- Une génération d'échauffement par méthode, configuration et mode. L'ordre tourne entre les essais. Chargement et échauffement exclus du débit. Recherche, cache, vérification et tirages inclus.
- La machine exécutait aussi une compilation par moments. Les chronos varient même quand le nombre de passages est identique. Les rapports proches de 1× ne suffisent pas à établir un gain. Les prompts répétitifs restent les plus favorables.
- Les [données brutes](lookup-blocks-mps-20261127.json) incluent l'ordre des essais, les temps, les suites de tokens et les empreintes du moteur.

```bash
python scripts/benchmark_lookup_revision.py \
  --baguette-source ../LLM \
  --target-checkpoint ../LLM/baguette-123m-sft.pt \
  --tokenizer ../LLM/tokenizer.json \
  --device mps --previous-ref 1573964 --extended \
  --output results/lookup-blocks-recheck.json
```
