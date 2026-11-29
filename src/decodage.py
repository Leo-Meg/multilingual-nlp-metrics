"""
Décodage : glouton, faisceau, échantillonnage — et la « malédiction du faisceau ».

D'où ça vient
-------------
TP n°5 de NLP multilingue — *« Decoding in NMT »* (Guillaume Wisniewski, M2).
Nous devions traduire un jeu de test avec JoeyNMT en faisant varier la taille du
faisceau (1, 5, 10, 15, 20) et rapporter le temps de décodage, les scores BLEU /
chrF / COMET, et le nombre d'hypothèses identiques au décodage glouton.

**Mon résultat était contre-intuitif et je l'avais mal expliqué.** Voici ce que
j'avais écrit dans mon rendu :

> *« The best BLEU (0.29), chrF (10.2), and CometKiwiDA (0.51) all occur at
> beam=1. Larger beams yield lower or stable scores. […] Beam search normally
> aims to find more probable translations by exploring multiple paths. However,
> if the model's probability distribution is skewed or if no length penalty is
> applied, exploring more candidates may lead to repetitive or suboptimal
> solutions. »*

L'intuition était bonne (« pas de pénalité de longueur ») mais je n'avais pas
compris le mécanisme, et je l'attribuais à un défaut de mon modèle. C'est en
réalité un phénomène **général et bien documenté** : la *beam search curse*
(Koehn & Knowles, 2017 ; Stahlberg & Byrne, 2019).

Ce module l'implémente et le reproduit sur un modèle que j'entraîne moi-même.
"""

from __future__ import annotations

import math
import random

from .corpus import DEBUT, FIN, INCONNU, segmenter_mots
from .ngrammes import ModeleNGramme


# --------------------------------------------------------------------------- #
# 1. Les algorithmes de décodage
# --------------------------------------------------------------------------- #


def decodage_glouton(modele: ModeleNGramme, amorce: list[str] | None = None,
                     longueur_max: int = 25,
                     longueur_min: int = 0) -> tuple[list[str], float]:
    """À chaque pas, on prend le mot le plus probable. Point.

    C'est le décodage le plus simple et, comme on va le voir, souvent le
    meilleur en pratique. Sa faiblesse théorique est réelle : un choix
    localement optimal peut mener à une impasse globale (le mot le plus probable
    maintenant peut n'ouvrir que sur des continuations médiocres).

    Args:
        longueur_min: interdit d'émettre ``<f>`` avant cette longueur.
            C'est le paramètre ``min_length`` de la génération Hugging Face, et
            il existe pour une raison très concrète que j'ai découverte en
            construisant ce module : le symbole de fin apparaît à la fin de
            *toutes* les phrases du corpus, donc il a énormément de contextes
            distincts, donc Kneser-Ney lui donne une probabilité de continuation
            élevée. Sans contrainte, le décodage glouton s'arrête au premier pas.
            Ce n'est pas un bug du modèle : c'est un modèle qui a compris que
            « s'arrêter » est toujours une option très probable.

    Returns:
        ``(séquence, log-probabilité totale)``.
    """
    contexte = [DEBUT] * (modele.ordre - 1) + (amorce or [])
    sortie = list(amorce or [])
    log_p = 0.0

    for _ in range(longueur_max):
        candidats = [m for m in modele.vocabulaire if m != INCONNU]
        if len(sortie) < longueur_min:
            candidats = [m for m in candidats if m != FIN]

        meilleur, meilleur_score = None, -math.inf
        for mot in candidats:
            score = math.log(max(modele.probabilite(tuple(contexte), mot), 1e-300))
            if score > meilleur_score:
                meilleur, meilleur_score = mot, score

        log_p += meilleur_score
        if meilleur == FIN:
            break
        sortie.append(meilleur)
        contexte.append(meilleur)

    return sortie, log_p


def normalisation_longueur(log_p: float, longueur: int, alpha: float = 0.0,
                           methode: str = "moyenne") -> float:
    """Normalise une log-probabilité par la longueur de l'hypothèse.

    Pourquoi c'est indispensable
    -----------------------------
    La log-probabilité d'une séquence est une **somme de termes négatifs**.
    Chaque mot ajouté la fait donc baisser, mécaniquement. Sans normalisation,
    un faisceau large préfère systématiquement les hypothèses **courtes** —
    jusqu'à la chaîne vide, qui a la meilleure probabilité de toutes.

    C'est le mécanisme exact que je cherchais dans mon rendu de M2 sans savoir
    le nommer.

    Deux méthodes
    -------------
    * ``"moyenne"`` : ``log P / |y|``, la log-probabilité moyenne par token.
      Normalisation complète, et la plus lisible.
    * ``"wu"`` : ``log P / ((5 + |y|) / 6)^alpha`` (Wu et al., 2016), la formule
      utilisée en traduction automatique.

    Un détail que j'ai découvert en construisant ce module et que je trouve
    instructif : **la formule de Wu ne normalise presque pas les sorties
    courtes**. Pour ``|y| = 1`` et ``alpha = 1``, le dénominateur vaut
    ``(5+1)/6 = 1`` — aucune pénalité. Elle a été calibrée pour des traductions
    de 20 à 40 tokens, pas pour des sorties de trois mots. Sur mon corpus jouet
    elle ne corrige donc rien, alors que la moyenne simple corrige tout.
    C'est un bon rappel : une formule empirique traîne toujours avec elle le
    régime dans lequel elle a été réglée.
    """
    if alpha == 0.0:
        return log_p
    if methode == "moyenne":
        return log_p / max(longueur, 1)
    penalite = ((5.0 + longueur) / 6.0) ** alpha
    return log_p / penalite


def recherche_faisceau(
    modele: ModeleNGramme, amorce: list[str] | None = None,
    largeur: int = 5, longueur_max: int = 25, alpha: float = 0.0,
    longueur_min: int = 0, methode_normalisation: str = "moyenne",
) -> list[tuple[list[str], float]]:
    """Recherche en faisceau (*beam search*).

    On maintient les ``largeur`` meilleures hypothèses partielles. À chaque pas,
    on étend chacune par tous les mots possibles, on trie, et on ne garde que
    les ``largeur`` meilleures.

    Args:
        alpha: exposant de normalisation par la longueur. C'est le paramètre
            qui manquait à mon expérience de M2.

    Returns:
        Les hypothèses terminées, triées par score décroissant.
    """
    debut = [DEBUT] * (modele.ordre - 1) + (amorce or [])
    faisceau: list[tuple[list[str], float]] = [(debut, 0.0)]
    terminees: list[tuple[list[str], float]] = []
    candidats_vocabulaire = [m for m in modele.vocabulaire if m != INCONNU]

    for pas in range(longueur_max):
        if not faisceau:
            break
        extensions: list[tuple[list[str], float]] = []
        for sequence, log_p in faisceau:
            contexte = tuple(sequence)
            mots_possibles = candidats_vocabulaire
            if pas < longueur_min:
                mots_possibles = [m for m in mots_possibles if m != FIN]
            for mot in mots_possibles:
                p = modele.probabilite(contexte, mot)
                nouveau_score = log_p + math.log(max(p, 1e-300))
                extensions.append((sequence + [mot], nouveau_score))

        extensions.sort(key=lambda x: x[1], reverse=True)

        faisceau = []
        for sequence, log_p in extensions:
            if len(faisceau) >= largeur:
                break
            if sequence[-1] == FIN:
                mots = [m for m in sequence if m not in (DEBUT, FIN)]
                terminees.append((mots, log_p))
            else:
                faisceau.append((sequence, log_p))

    # Les hypothèses non terminées comptent aussi : sinon, avec un faisceau
    # étroit, on peut ne rien renvoyer du tout.
    for sequence, log_p in faisceau:
        terminees.append(([m for m in sequence if m not in (DEBUT, FIN)], log_p))

    terminees.sort(
        key=lambda x: normalisation_longueur(x[1], len(x[0]), alpha,
                                             methode_normalisation),
        reverse=True,
    )
    return terminees


def echantillonnage(
    modele: ModeleNGramme, amorce: list[str] | None = None,
    longueur_max: int = 25, temperature: float = 1.0,
    top_k: int | None = None, top_p: float | None = None,
    graine: int = 0, longueur_min: int = 0,
) -> tuple[list[str], float]:
    """Échantillonnage, avec température, top-k et top-p (*nucleus*).

    * **température** — divise les log-probabilités avant renormalisation.
      ``< 1`` accentue les écarts (plus sûr, plus répétitif) ; ``> 1`` les
      aplatit (plus varié, moins cohérent).
    * **top-k** — ne garde que les ``k`` mots les plus probables.
    * **top-p** (Holtzman et al., 2020) — ne garde que le plus petit ensemble
      dont la probabilité cumulée dépasse ``p``.

    La différence entre top-k et top-p est plus profonde qu'il n'y paraît. top-k
    garde toujours le **même nombre** de candidats, que la distribution soit
    piquée ou plate. top-p garde un nombre **variable** : peu de candidats quand
    le modèle est sûr, beaucoup quand il hésite. C'est précisément l'argument de
    l'article « The Curious Case of Neural Text Degeneration ».
    """
    rng = random.Random(graine)
    contexte = [DEBUT] * (modele.ordre - 1) + (amorce or [])
    sortie = list(amorce or [])
    log_p_total = 0.0
    candidats_vocabulaire = [m for m in modele.vocabulaire if m != INCONNU]

    for _ in range(longueur_max):
        mots_possibles = candidats_vocabulaire
        if len(sortie) < longueur_min:
            mots_possibles = [m for m in mots_possibles if m != FIN]
        probas = [(m, modele.probabilite(tuple(contexte), m))
                  for m in mots_possibles]

        if temperature != 1.0:
            probas = [(m, p ** (1.0 / max(temperature, 1e-6))) for m, p in probas]

        probas.sort(key=lambda x: x[1], reverse=True)

        if top_k is not None:
            probas = probas[:top_k]

        if top_p is not None:
            total = sum(p for _, p in probas) or 1.0
            cumul, gardes = 0.0, []
            for mot, p in probas:
                gardes.append((mot, p))
                cumul += p / total
                if cumul >= top_p:
                    break
            probas = gardes

        total = sum(p for _, p in probas)
        if total <= 0:
            break
        tirage = rng.random() * total
        cumul = 0.0
        choisi = probas[-1][0]
        for mot, p in probas:
            cumul += p
            if cumul >= tirage:
                choisi = mot
                break

        log_p_total += math.log(max(
            modele.probabilite(tuple(contexte), choisi), 1e-300))
        if choisi == FIN:
            break
        sortie.append(choisi)
        contexte.append(choisi)

    return sortie, log_p_total


# --------------------------------------------------------------------------- #
# 2. Diagnostic
# --------------------------------------------------------------------------- #


def diversite(sequences: list[list[str]], n: int = 2) -> float:
    """Proportion de n-grammes distincts — mesure la répétitivité (*distinct-n*).

    Une valeur proche de 1 signifie que le texte ne se répète pas. Une valeur
    basse est le symptôme classique de la dégénérescence par décodage glouton
    ou par faisceau : « le le le le » ou des boucles de phrases.
    """
    tous = [tuple(s[i:i + n]) for s in sequences for i in range(len(s) - n + 1)]
    if not tous:
        return 0.0
    return len(set(tous)) / len(tous)


def taux_repetition(sequence: list[str]) -> float:
    """Proportion de tokens qui répètent immédiatement le précédent."""
    if len(sequence) < 2:
        return 0.0
    return sum(a == b for a, b in zip(sequence, sequence[1:])) / (len(sequence) - 1)


def experience_taille_faisceau(
    modele: ModeleNGramme, largeurs: list[int], amorce: list[str] | None = None,
    alpha: float = 0.0, longueur_max: int = 20, longueur_min: int = 0,
) -> list[dict]:
    """Reproduit l'expérience du TP n°5 : que se passe-t-il quand le faisceau grandit ?"""
    resultats = []
    reference, _ = decodage_glouton(modele, amorce, longueur_max,
                                    longueur_min=longueur_min)

    for largeur in largeurs:
        hypotheses = recherche_faisceau(modele, amorce, largeur=largeur,
                                        longueur_max=longueur_max, alpha=alpha,
                                        longueur_min=longueur_min)
        meilleure, log_p = hypotheses[0]
        resultats.append({
            "largeur": largeur,
            "sequence": meilleure,
            "longueur": len(meilleure),
            "log_probabilite": log_p,
            "log_prob_par_mot": log_p / max(len(meilleure), 1),
            "identique_au_glouton": meilleure == reference,
            "repetition": taux_repetition(meilleure),
            "nb_hypotheses": len(hypotheses),
        })
    return resultats


if __name__ == "__main__":
    from .corpus import CORPUS_PARALLELE

    print("=== Décodage : glouton, faisceau, échantillonnage ===\n")

    # J'entraîne sur tout le corpus français : ici je ne cherche pas à
    # généraliser, je cherche un modèle sur lequel décoder.
    modele = ModeleNGramme(ordre=3, lissage="kneser_ney", seuil_unk=0)
    modele.entrainer(CORPUS_PARALLELE["francais"])
    print(f"modèle trigramme, vocabulaire de {len(modele.vocabulaire)} mots\n")

    amorce = ["le"]

    # -- 1. Glouton --------------------------------------------------------- #
    print("--- Décodage glouton ---\n")
    sequence, log_p = decodage_glouton(modele, amorce, longueur_max=20,
                                       longueur_min=6)
    print(f"  « {' '.join(sequence)} »")
    print(f"  log P = {log_p:.2f} | {len(sequence)} mots | "
          f"log P/mot = {log_p / len(sequence):.3f}\n")

    # -- 2. La malédiction du faisceau -------------------------------------- #
    print("--- L'expérience du TP n°5 : quand le faisceau grandit ---\n")
    largeurs = [1, 2, 5, 10, 20]

    for alpha, titre in ((0.0, "SANS normalisation par la longueur"),
                         (1.0, "AVEC normalisation (log P moyenne par mot)")):
        print(f"  {titre}\n")
        resultats = experience_taille_faisceau(modele, largeurs, amorce,
                                               alpha=alpha, longueur_min=0)
        print(f"    {'largeur':>7} | {'longueur':>8} | {'log P':>9} | "
              f"{'log P/mot':>10} | {'répét.':>7} | = glouton")
        print("    " + "-" * 66)
        for r in resultats:
            print(f"    {r['largeur']:>7} | {r['longueur']:>8} | "
                  f"{r['log_probabilite']:>9.2f} | {r['log_prob_par_mot']:>10.3f} | "
                  f"{r['repetition']:>7.2f} | "
                  f"{'oui' if r['identique_au_glouton'] else 'non'}")
        print()
        print(f"    exemple à largeur 20 : « {' '.join(resultats[-1]['sequence'])} »\n")

    print(
        "  LA MALÉDICTION DU FAISCEAU, expliquée\n"
        "  --------------------------------------\n"
        "  SANS normalisation, le décodage renvoie « le » — un seul mot — quelle\n"
        "  que soit la largeur du faisceau. Ce n'est pas un bug : c'est\n"
        "  l'hypothèse la PLUS PROBABLE. La log-probabilité d'une séquence est\n"
        "  une SOMME DE TERMES NÉGATIFS, donc chaque mot ajouté la fait baisser.\n"
        "  Mieux chercher, c'est donc mieux trouver… les séquences les plus\n"
        "  courtes. À la limite, l'optimum est la chaîne vide.\n"
        "\n"
        "  AVEC normalisation par la longueur, le même modèle produit des phrases\n"
        "  complètes et fluides. Le modèle n'a pas changé — seul le critère de\n"
        "  sélection a changé.\n"
        "\n"
        "  C'est exactement ce que j'observais dans mon TP de M2 sans savoir le\n"
        "  nommer : « the best BLEU, chrF and COMET all occur at beam=1 ».\n"
        "  Ce n'était pas un défaut de mon modèle. C'est la beam search curse\n"
        "  (Koehn & Knowles 2017 ; Stahlberg & Byrne 2019), et elle est si\n"
        "  générale que Stahlberg & Byrne ont montré que la traduction la PLUS\n"
        "  PROBABLE selon un modèle de TA neuronale est souvent… la chaîne vide.\n"
    )

    # -- 3. Échantillonnage -------------------------------------------------- #
    print("--- Échantillonnage : température, top-k, top-p ---\n")
    print(f"  {'réglage':>28} | {'répét.':>7} | texte")
    print("  " + "-" * 78)
    configurations = [
        ("température 0,3", dict(temperature=0.3)),
        ("température 1,0", dict(temperature=1.0)),
        ("température 1,5", dict(temperature=1.5)),
        ("top-k = 3", dict(top_k=3)),
        ("top-k = 20", dict(top_k=20)),
        ("top-p = 0,9 (nucleus)", dict(top_p=0.9)),
        ("top-p = 0,5", dict(top_p=0.5)),
    ]
    for nom, options in configurations:
        sequence, _ = echantillonnage(modele, amorce, longueur_max=14,
                                      graine=3, longueur_min=7, **options)
        texte = " ".join(sequence)
        if len(texte) > 44:
            texte = texte[:41] + "…"
        print(f"  {nom:>28} | {taux_repetition(sequence):>7.2f} | {texte}")

    print("\n  Diversité (bigrammes distincts) sur 20 générations :\n")
    print(f"    {'réglage':>28} | {'distinct-2':>10}")
    print("    " + "-" * 42)
    for nom, options in configurations:
        echantillons = [
            echantillonnage(modele, amorce, longueur_max=14, graine=g,
                            longueur_min=7, **options)[0]
            for g in range(20)
        ]
        print(f"    {nom:>28} | {diversite(echantillons, 2):>10.3f}")

    print(
        "\n  Ce que montre ce tableau\n"
        "  ------------------------\n"
        "  * La température basse produit un texte sûr et répétitif ; la\n"
        "    température haute, un texte varié et incohérent. C'est le même\n"
        "    arbitrage partout en génération.\n"
        "\n"
        "  * top-k garde TOUJOURS k candidats, que le modèle soit sûr ou non.\n"
        "    top-p en garde un nombre VARIABLE : peu quand la distribution est\n"
        "    piquée, beaucoup quand elle est plate. C'est pour ça que top-p\n"
        "    (nucleus) s'est imposé — il s'adapte à l'incertitude locale du\n"
        "    modèle au lieu de lui imposer une largeur fixe.\n"
        "\n"
        "  * Aucun de ces réglages n'améliore le modèle. Ils déplacent le\n"
        "    curseur entre deux échecs : la répétition et l'incohérence."
    )
