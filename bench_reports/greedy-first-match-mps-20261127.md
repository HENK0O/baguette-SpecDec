# Vérification greedy dès le premier token confirmé

Mesures du 27 novembre 2026 sur Apple M5, macOS 27.3, MPS et PyTorch 2.8.0. Le modèle est Baguette SFT 123 M en FP32. Les trois méthodes utilisent les mêmes poids, le même tokenizer et le même cache d'attention.

## Modification

La version `316fd28` effectue deux contrôles token par token sur une suite peu éprouvée. Le deuxième contrôle impose un passage séparé dans Baguette avant de lancer la vérification par bloc.

La nouvelle version peut intégrer ce contrôle dans le bloc en greedy, dès que le premier token correspond. Le masque causal préserve le contexte propre à chaque position. Le moteur émet uniquement les tokens confirmés jusqu'au premier désaccord et, s'il y en a un, écrit le token de correction à cette position dans le cache.

Un bloc rejeté rétablit les deux contrôles jusqu'à un bloc entièrement accepté. Un rejet sur le deuxième token rétablit cette étape immédiatement. La règle de repli sur les blocs peu productifs continue de s'appliquer au-delà de cette première vérification. En échantillonnage, le bloc démarre toujours après deux contrôles tant que deux blocs n'ont pas été entièrement acceptés.

## Résultats

Les **24 sorties greedy** sont identiques token par token pour les trois méthodes. Les compteurs incluent le passage initial sur le prompt. Les rapports de débit sont des médianes de trois essais appariés. La dernière colonne donne l'étendue des trois rapports face à la version précédente.

| Prompt | Passages cible, seul → précédent → nouveau | Nouveau / Baguette seul | Nouveau / précédent | Étendue / précédent |
| --- | ---: | ---: | ---: | ---: |
| Bonjour, je suis | 64 → 59 → 58 | 1,020× | 1,401× | 1,035× à 2,105× |
| Explication de la pluie | 64 → 42 → 39 | 1,664× | 0,958× | 0,880× à 1,190× |
| Organisation Python | 64 → 64 → 63 | 0,941× | 1,013× | 1,012× à 1,029× |
| Copie vélo | 64 → 49 → 47 | 1,370× | 1,078× | 0,959× à 1,080× |
| Copie bibliothèque | 64 → 11 → 9 | 5,338× | 1,191× | 1,087× à 1,228× |
| CSV répété | 64 → 15 → 12 | 4,146× | 1,351× | 1,323× à 1,423× |
| Copie train | 64 → 23 → 19 | 2,849× | 1,060× | 1,005× à 1,223× |
| Horaires du marché | 25 → 22 → 21 | 1,157× | 1,089× | 1,041× à 1,121× |

Sur la copie « bibliothèque » et le CSV répété, les trois essais sont plus rapides que le moteur précédent. Leurs gains médians sont respectivement de **19 %** et **35 %**. Les appels diminuent sur chacun des huit prompts, de **855 à 804** au total sur les 24 essais. Le prompt sur la pluie illustre le coût variable d'un passage. Il passe de 42 à 39 appels avec un débit médian légèrement inférieur à l'ancien moteur. Sur « Bonjour, je suis », l'étendue des mesures et la réduction d'un seul appel ne permettent pas d'attribuer précisément le gain de débit à la modification.

Les résultats bruts contiennent les prompts, l'ordre des mesures, les durées, le compteur `early_greedy_blocks` et toutes les suites de tokens. [Données brutes](greedy-first-match-mps-20261127.json)

## Protocole

- Huit prompts, budget de 64 nouveaux tokens, trois répétitions par prompt. Les graines 0, 1 et 42 distinguent les répétitions en greedy.
- Trois méthodes mesurées dans un même processus. La référence génère un token à la fois avec cache. Les deux versions spéculatives utilisent des blocs d'au plus 8 tokens. La seule différence entre les deux versions spéculatives est le moteur de vérification au-dessus du cache.
- Un échauffement complet par méthode et prompt. L'ordre tourne entre les trois répétitions. Le débit exclut le chargement et l'échauffement, et inclut la recherche de propositions et les corrections.
- D'autres calculs GPU tournaient par moments sur le Mac. Les chronos varient, y compris lorsque le nombre de passages est identique. La réduction des passages se lit indépendamment du débit. Ce jeu de prompts reprend des cas du rapport précédent et sert à comparer la révision.

```bash
python scripts/benchmark_lookup_revision.py \
  --baguette-source ../LLM \
  --target-checkpoint ../LLM/baguette-123m-sft.pt \
  --tokenizer ../LLM/tokenizer.json \
  --device mps --previous-ref 316fd28 --extended --mode greedy \
  --workloads greeting rain python copy-demo copy-library repeated-csv new-copy alternatives \
  --block-length 8 --output results/greedy-first-match.json
```

## Essai avec des blocs de 16 tokens

Deux cas répétitifs ont été remesurés avec une limite de 16 tokens pour les deux moteurs spéculatifs. Les six sorties correspondent à Baguette seul. Les durées sont appariées entre méthodes pour cette limite. Les mesures à 8 et à 16 proviennent de sessions distinctes.

| Prompt | Passages cible, seul → précédent → nouveau | Nouveau / Baguette seul | Nouveau / précédent |
| --- | ---: | ---: | ---: |
| Copie bibliothèque | 64 → 7 → 5 | 8,689× | 1,512× |
| CSV répété | 64 → 12 → 10 | 3,880× | 1,187× |

Avec le moteur actuel, passer de 8 à 16 réduit le nombre d'appels de 9 à 5 sur la copie bibliothèque et de 12 à 10 sur le CSV. Le débit du CSV reste variable. Un essai à 16 tombe à 0,69× celui de l'ancien moteur à largeur identique. Le réglage de 8 tokens reste la valeur par défaut.

Pour reproduire cet essai, utiliser `--workloads copy-library repeated-csv --block-length 16` dans la commande ci-dessus. [Données brutes à 16 tokens](greedy-first-match-mps-20261127-k16.json)

## Contrôle en échantillonnage

Quatre comparaisons sur les prompts Python et bibliothèque, avec les graines 0 et 42, donnent les mêmes tokens et les mêmes nombres de passages qu'avant la modification. Ces essais vérifient le comportement de l'autre mode. Les mesures ne montrent pas de gain de débit régulier en échantillonnage.

Pour les reproduire, utiliser `--mode sampling --workloads python copy-library --seeds 0 42 --block-length 8`. [Données brutes du contrôle](greedy-first-match-mps-20261127-sampling.json)
