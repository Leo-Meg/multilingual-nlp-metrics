"""
Tests de la version 3 — décodage.

    python -m tests.test_decodage
"""

from __future__ import annotations

import math

from src.corpus import CORPUS_PARALLELE, FIN, INCONNU
from src.decodage import (
    decodage_glouton,
    diversite,
    echantillonnage,
    experience_taille_faisceau,
    normalisation_longueur,
    recherche_faisceau,
    taux_repetition,
)
from src.ngrammes import ModeleNGramme


def _modele() -> ModeleNGramme:
    m = ModeleNGramme(ordre=3, lissage="kneser_ney", seuil_unk=0)
    m.entrainer(CORPUS_PARALLELE["francais"])
    return m


MODELE = _modele()


# --------------------------------------------------------------------------- #
# Glouton
# --------------------------------------------------------------------------- #


def test_glouton_deterministe() -> None:
    a = decodage_glouton(MODELE, ["le"], longueur_max=15, longueur_min=5)
    b = decodage_glouton(MODELE, ["le"], longueur_max=15, longueur_min=5)
    assert a == b


def test_glouton_respecte_la_longueur_minimale() -> None:
    sequence, _ = decodage_glouton(MODELE, ["le"], longueur_max=20, longueur_min=8)
    assert len(sequence) >= 8


def test_glouton_ne_produit_jamais_de_symboles_speciaux() -> None:
    sequence, _ = decodage_glouton(MODELE, ["le"], longueur_max=15, longueur_min=6)
    assert FIN not in sequence
    assert INCONNU not in sequence


def test_le_modele_veut_s_arreter_tout_de_suite() -> None:
    """Le comportement qui m'a surpris, et qui a du sens.

    ``<f>`` termine TOUTES les phrases du corpus, donc il a énormément de
    contextes distincts, donc Kneser-Ney lui donne une forte probabilité de
    continuation. Sans contrainte de longueur minimale, le décodage s'arrête
    immédiatement. Ce n'est pas un bug : c'est un modèle qui a appris que
    « s'arrêter » est toujours plausible.
    """
    sequence, _ = decodage_glouton(MODELE, ["le"], longueur_max=20, longueur_min=0)
    assert len(sequence) == 1


# --------------------------------------------------------------------------- #
# Normalisation par la longueur
# --------------------------------------------------------------------------- #


def test_alpha_nul_ne_change_rien() -> None:
    assert normalisation_longueur(-10.0, 5, alpha=0.0) == -10.0


def test_normalisation_moyenne() -> None:
    assert normalisation_longueur(-10.0, 5, alpha=1.0, methode="moyenne") == -2.0


def test_la_formule_de_wu_ne_normalise_pas_les_sorties_courtes() -> None:
    """Le détail que j'ai découvert en construisant ce module.

    Pour ``|y| = 1``, le dénominateur ``(5+1)/6`` vaut exactement 1 : aucune
    pénalité. La formule a été calibrée pour des traductions de 20-40 tokens.
    """
    assert normalisation_longueur(-2.0, 1, alpha=1.0, methode="wu") == -2.0
    assert normalisation_longueur(-2.0, 1, alpha=1.0, methode="moyenne") == -2.0
    # Sur une sortie longue, les deux méthodes divergent nettement.
    wu = normalisation_longueur(-40.0, 20, alpha=1.0, methode="wu")
    moyenne = normalisation_longueur(-40.0, 20, alpha=1.0, methode="moyenne")
    assert wu != moyenne
    assert moyenne == -2.0


# --------------------------------------------------------------------------- #
# Faisceau
# --------------------------------------------------------------------------- #


def test_faisceau_renvoie_des_hypotheses_triees() -> None:
    hypotheses = recherche_faisceau(MODELE, ["le"], largeur=5, longueur_max=10,
                                    alpha=1.0)
    assert len(hypotheses) > 1
    scores = [normalisation_longueur(lp, len(s), 1.0) for s, lp in hypotheses]
    assert scores == sorted(scores, reverse=True)


def test_faisceau_large_trouve_au_moins_aussi_bien() -> None:
    """Propriété attendue : un faisceau plus large ne peut pas trouver PIRE
    (au sens de la log-probabilité brute)."""
    etroit = recherche_faisceau(MODELE, ["le"], largeur=1, longueur_max=12)[0]
    large = recherche_faisceau(MODELE, ["le"], largeur=20, longueur_max=12)[0]
    assert large[1] >= etroit[1] - 1e-9, (etroit[1], large[1])


def test_la_malediction_du_faisceau() -> None:
    """Le résultat central de cette version.

    Sans normalisation, l'hypothèse la plus probable est la plus COURTE, quelle
    que soit la largeur du faisceau. Avec normalisation, on obtient des phrases
    complètes — sans avoir touché au modèle.
    """
    sans = experience_taille_faisceau(MODELE, [1, 5, 20], ["le"],
                                      alpha=0.0, longueur_min=0, longueur_max=15)
    avec = experience_taille_faisceau(MODELE, [1, 5, 20], ["le"],
                                      alpha=1.0, longueur_min=0, longueur_max=15)

    assert all(r["longueur"] == 1 for r in sans), [r["longueur"] for r in sans]
    assert all(r["longueur"] >= 5 for r in avec), [r["longueur"] for r in avec]
    # Le modèle est le même : seule la fonction de score a changé.
    assert all(r["log_prob_par_mot"] > s["log_prob_par_mot"]
               for r, s in zip(avec, sans))


# --------------------------------------------------------------------------- #
# Échantillonnage
# --------------------------------------------------------------------------- #


def test_echantillonnage_reproductible_a_graine_fixee() -> None:
    a = echantillonnage(MODELE, ["le"], longueur_max=12, graine=1, longueur_min=5)
    b = echantillonnage(MODELE, ["le"], longueur_max=12, graine=1, longueur_min=5)
    assert a == b


def test_deux_graines_donnent_deux_textes() -> None:
    a, _ = echantillonnage(MODELE, ["le"], longueur_max=12, graine=1, longueur_min=6)
    b, _ = echantillonnage(MODELE, ["le"], longueur_max=12, graine=99, longueur_min=6)
    assert a != b


def test_top_k_un_equivaut_au_glouton() -> None:
    """Avec k = 1, l'échantillonnage n'a plus aucun choix : c'est du glouton."""
    glouton, _ = decodage_glouton(MODELE, ["le"], longueur_max=12, longueur_min=6)
    echantillon, _ = echantillonnage(MODELE, ["le"], longueur_max=12,
                                     top_k=1, graine=42, longueur_min=6)
    assert echantillon == glouton


def test_la_temperature_controle_la_diversite() -> None:
    """Le résultat que je voulais pouvoir tracer plutôt que régler à l'aveugle."""
    def mesurer(temperature: float) -> float:
        echantillons = [
            echantillonnage(MODELE, ["le"], longueur_max=14, graine=g,
                            temperature=temperature, longueur_min=7)[0]
            for g in range(20)
        ]
        return diversite(echantillons, 2)

    basse, haute = mesurer(0.3), mesurer(1.5)
    assert haute > basse + 0.2, (basse, haute)


def test_top_p_plus_restrictif_reduit_la_diversite() -> None:
    def mesurer(p: float) -> float:
        echantillons = [
            echantillonnage(MODELE, ["le"], longueur_max=14, graine=g,
                            top_p=p, longueur_min=7)[0]
            for g in range(20)
        ]
        return diversite(echantillons, 2)

    assert mesurer(0.5) < mesurer(0.95)


# --------------------------------------------------------------------------- #
# Diagnostics
# --------------------------------------------------------------------------- #


def test_diversite_cas_limites() -> None:
    assert diversite([["a", "b", "a", "b"]], 2) == 2 / 3   # (a,b) (b,a) (a,b)
    assert diversite([["a", "b", "c"]], 2) == 1.0
    assert diversite([], 2) == 0.0


def test_taux_repetition() -> None:
    assert taux_repetition(["a", "a", "a"]) == 1.0
    assert taux_repetition(["a", "b", "c"]) == 0.0
    assert taux_repetition(["a"]) == 0.0
    assert math.isclose(taux_repetition(["a", "a", "b"]), 0.5)


def executer_tous_les_tests() -> None:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    echecs = 0
    for test in tests:
        try:
            test()
            print(f"  [OK]     {test.__name__}")
        except AssertionError as e:
            echecs += 1
            print(f"  [ÉCHEC]  {test.__name__} : {e}")
    print(f"\n{len(tests) - echecs}/{len(tests)} tests passés.")
    if echecs:
        raise SystemExit(1)


if __name__ == "__main__":
    print("=== Tests — version 3 : décodage ===\n")
    executer_tous_les_tests()
