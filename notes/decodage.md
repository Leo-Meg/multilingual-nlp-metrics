# Le décodage, et la « malédiction du faisceau »

> Étape 3 sur 3 du dépôt.

> **Où j'en suis.** Un modèle de langue donne des probabilités. Il reste à en
> tirer du texte, et une bonne partie de la qualité perçue dépend de cette
> étape. Cette étape répare une explication que j'avais donnée de travers en
> M2.

---

## Nouveautés par rapport à l'étape 2

| Fichier | Ce que j'ajoute |
|---|---|
| `src/decodage.py` | Décodage glouton, recherche en faisceau, normalisation par la longueur (deux formules), échantillonnage avec température / top-k / top-p, mesures de diversité et de répétition, et la reproduction de l'expérience du TP n°5. |
| `tests/test_decodage.py` | 17 tests, dont la démonstration que la formule de Wu ne normalise pas les sorties courtes. |

## Origine universitaire, et une explication à corriger

**TP n°5 de NLP multilingue.** *« Decoding in NMT »* (Guillaume Wisniewski, M2).

Nous devions traduire un jeu de test avec JoeyNMT en faisant varier la taille du
faisceau (1, 5, 10, 15, 20) et rapporter temps, BLEU, chrF, COMET, et le nombre
d'hypothèses identiques au glouton.

Mon résultat était **contre-intuitif**, les meilleurs scores étaient obtenus
avec le faisceau le plus étroit, et voici ce que j'avais écrit.

> *« The best BLEU (0.29), chrF (10.2), and CometKiwiDA (0.51) all occur at
> beam=1. […] Beam search normally aims to find more probable translations by
> exploring multiple paths. However, if the model's probability distribution is
> skewed or if no length penalty is applied, exploring more candidates may lead
> to repetitive or suboptimal solutions. »*

L'intuition était bonne (« pas de pénalité de longueur ») mais je n'avais pas
compris le mécanisme, et je l'attribuais à un défaut de **mon** modèle. C'est en
réalité un phénomène général et bien documenté, la *beam search curse*
(Koehn & Knowles, 2017. Stahlberg & Byrne, 2019).

Ici je le reproduis sur un modèle que j'entraîne moi-même, et je montre la
correction.

## Lancer le code

```bash
python -m src.decodage
```

```bash
python -m tests.test_decodage
```

---

## Résultat n°1, la malédiction du faisceau, reproduite

**Sans normalisation par la longueur :**

| largeur du faisceau | longueur | log P | log P/mot | sortie |
|---:|---:|---:|---:|---|
| 1 | 1 | −2,06 | −2,056 | `le` |
| 5 | 1 | −2,06 | −2,056 | `le` |
| **20** | **1** | −2,06 | −2,056 | **`le`** |

**Avec normalisation (log-probabilité moyenne par mot) :**

| largeur | longueur | log P | log P/mot | sortie |
|---:|---:|---:|---:|---|
| 1 | 8 | −9,35 | −1,168 | `le système produit une réponse en quelques secondes` |
| 5 | 8 | −9,35 | −1,168 | idem |
| **20** | **9** | −10,26 | **−1,140** | `le chien court vers la maison quand il pleut` |

**Le modèle n'a pas changé. Seul le critère de sélection a changé.**

### Le mécanisme, en une phrase

La log-probabilité d'une séquence est une **somme de termes négatifs**. Chaque
mot ajouté la fait baisser, mécaniquement. Un faisceau plus large explore mieux, et trouve donc mieux les séquences les **plus courtes**, qui sont
mathématiquement les plus probables. À la limite, l'hypothèse optimale est la
chaîne vide.

Stahlberg & Byrne (2019) ont montré que c'est littéralement le cas, pour de
nombreux modèles de traduction neuronale, la sortie de probabilité maximale
**est** la chaîne vide. Les systèmes ne fonctionnent que parce que le faisceau
est trop étroit pour la trouver.

> Autrement dit. **beam search marche parce qu'il cherche mal**.

---

## Résultat n°2, un détail découvert en construisant le module

La formule de normalisation de Wu et al. (2016).

```
score = log P / ((5 + |y|) / 6)^α
```

Pour `|y| = 1` et `α = 1`, le dénominateur vaut `(5+1)/6 = 1`, **aucune
pénalité**. La formule a été calibrée pour des traductions de 20 à 40 tokens,
sur mon corpus jouet, elle ne corrige rien, alors que la moyenne simple
(`log P / |y|`) corrige tout.

C'est un bon rappel, une formule empirique traîne toujours avec elle le régime
dans lequel elle a été réglée. Vérifié dans
`test_la_formule_de_wu_ne_normalise_pas_les_sorties_courtes`.

---

## Résultat n°3, un comportement surprenant, qui a du sens

Sans contrainte de longueur minimale, mon décodage glouton s'arrête au **premier
pas**. Diagnostic. `<f>` termine *toutes* les phrases du corpus, donc il a
énormément de contextes distincts, donc Kneser-Ney lui donne une probabilité de
continuation élevée après n'importe quoi.

Le modèle n'a pas de bug. Il a correctement appris que « s'arrêter » est toujours
une option plausible en français.

C'est pour cela que la génération Hugging Face expose un paramètre `min_length`.
Je l'ai réimplémenté sous le nom `longueur_min`, après avoir rencontré le
problème dans mon propre code.

---

## Résultat n°4, température, top-k, top-p

Diversité mesurée (`distinct-2`) sur 20 générations.

| réglage | distinct-2 | exemple |
|---|---:|---|
| température 0,3 | **0,417** | `le système produit une réponse en quelques…` |
| température 1,0 | 0,985 | `le train langues beaucoup avec quartier la` |
| température 1,5 | **0,992** | `le une manuellement structure l'école tro…` |
| top-k = 3 | **0,390** | `le système produit une réponse en quelques…` |
| top-k = 20 | 0,819 | `le modèle nécessite énormément de chaque…` |
| top-p = 0,9 | 0,961 | `le professeur ne deux langue structure de…` |
| top-p = 0,5 | 0,770 | `le modèle nécessite énormément de mots rares` |

Trois lectures.

1. **La température est l'arbitrage sûreté / diversité.** Basse, le texte est
   fluide et répétitif, haute, varié et incohérent. C'est littéralement le
   paramètre `temperature=0.8` que je réglais à l'aveugle en M2, je peux
   maintenant en tracer la courbe.

2. **top-k et top-p ne font pas la même chose.** top-k garde **toujours** `k`
   candidats, que le modèle soit sûr ou non. top-p en garde un nombre
   **variable.** Peu quand la distribution est piquée, beaucoup quand elle est
   plate. C'est précisément l'argument de Holtzman et al. (2020), et la raison
   pour laquelle *nucleus sampling* s'est imposé, il s'adapte à l'incertitude
   locale du modèle au lieu de lui imposer une largeur fixe.

3. **Aucun de ces réglages n'améliore le modèle.** Ils déplacent le curseur
   entre deux échecs, la répétition et l'incohérence.

---

## Ce que ce projet m'a appris, au total

Trois métriques, trois illusions.

| métrique | ce qu'elle semble mesurer | ce qu'elle mesure vraiment |
|---|---|---|
| **perplexité** (étape 1) | la qualité d'un modèle de langue | l'incertitude **sur une segmentation et un vocabulaire donnés**, et elle récompense le refus de prédire |
| **BLEU** (étape 2) | la qualité d'une traduction | la ressemblance de surface à **une** référence, en étant aveugle à l'ordre des constituants |
| **log-probabilité** (étape 3) | la meilleure sortie | la sortie la plus **courte**, si on ne la normalise pas |

Dans les trois cas, le nombre n'est pas faux, c'est son interprétation qui l'est.
Et dans les trois cas, l'artefact **avantage systématiquement** un côté, les
langues à forte morphologie pour la perplexité, les traductions littérales pour
BLEU, les sorties tronquées pour le décodage.

C'est ce que je retiens de mon cours de NLP multilingue, et c'est pour ça que
j'ai voulu reprendre ces trois TP ensemble.

---

## Ce que ce projet ne fait pas

- **Pas de vrai système de traduction.** Mes modèles sont des n-grammes sur
  40 phrases, les mécanismes sont les mêmes, les chiffres n'ont aucune valeur
  absolue.
- **Pas de COMET ni de BLEURT.** Les métriques neuronales demandent des modèles
  pré-entraînés. Je les avais utilisées en M2 (`Unbabel/wmt22-comet-da`).
- **Pas de sacreBLEU.** Je montre *pourquoi* il existe plutôt que de l'appeler.
