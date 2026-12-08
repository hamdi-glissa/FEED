import re

from backend.contract import Action, ModuleName as M, Problem, ProblemType as P, Profile, PROBLEM_TO_MODULE
from backend.orchestrator import decision as dec
from backend.orchestrator import messages as msg


def prof(*problems) -> Profile:
    return Profile(dataset_id="t", data_version=1, problems=list(problems))


MISSING = Problem(type=P.MISSING_VALUES, count=312, where=["age", "prix"],
                  detail="312 valeurs de type N/A, null ou ? interprétées comme manquantes")
DUPS = Problem(type=P.DUPLICATES, count=14, detail="12 exacts, 2 approchés")


def test_every_problem_type_and_module_has_a_french_label():
    assert set(msg.PROBLEM_LABELS) == set(P) and set(msg.MODULE_LABELS) == set(M)


def test_redirect_message_has_the_four_parts():
    text = dec.decide(M.MINING, prof(MISSING, DUPS)).message
    assert "« Fouille »" in text and "pas prêtes" in text                 # 1. choix + pourquoi
    assert "Valeurs manquantes : 312 cellule(s) vide(s)" in text          # 2. liste précise
    assert "312 valeurs de type N/A" in text and "concerné : age, prix" in text
    assert "Lignes en double : 14" in text and "12 exacts, 2 approchés" in text
    assert "Parcours : Nettoyage → Fouille" in text                       # 3. guidage
    assert "Étape obligatoire" in text and "vous revenez à « Fouille »" in text   # 4. retour


def test_reason_depends_on_the_chosen_module():
    a = dec.decide(M.MINING, prof(MISSING)).message
    b = dec.decide(M.LABELING, prof(MISSING)).message
    assert "fouille" in a and "étiquetage" in b and a != b
    assert "Parcours : Nettoyage → Étiquetage & Augmentation" in b


def test_message_lists_only_what_cleaning_will_fix():
    text = dec.decide(M.MINING, prof(MISSING, Problem(type=P.CLASS_IMBALANCE, count=30))).message
    assert "Valeurs manquantes" in text and "déséquilibrées" not in text
    assert "(1 point)" in text


def test_no_technical_identifier_leaks_to_the_user():
    p = prof(*[Problem(type=t, count=3, where=["c1"]) for t in P if PROBLEM_TO_MODULE[t] == M.CLEANING])
    text = dec.decide(M.LABELING, p).message
    for t in P:
        assert t.value not in text, t.value                 # ex. "missing_values", "near_duplicates"
    assert not re.search(r"\bcleaning\b|\bmining\b|\blabeling\b", text)


def test_long_lists_are_truncated():
    many = prof(*[Problem(type=t, count=1) for t in P if PROBLEM_TO_MODULE[t] == M.CLEANING])
    text = msg.problem_lines(many.problems)
    assert text.count("\n- ") == msg.MAX_PROBLEMS_LISTED         # 8 lignes + « … et N autre(s) »
    assert "… et 3 autre(s) problème(s)" in text
    wide = Problem(type=P.MISSING_VALUES, count=9, where=[f"c{i}" for i in range(9)])
    assert "c4 et 4 autre(s)" in msg.problem_line(wide)


def test_count_hidden_when_meaningless():
    line = msg.problem_line(Problem(type=P.ENCODING, count=1, detail="latin-1"))
    assert line == "- Accents ou caractères mal lus (problème d'encodage) (latin-1)"
    assert msg.problem_line(Problem(type=P.UNLABELED, count=0)) == "- Données sans étiquettes"


def test_redirect_keeps_the_exact_instruction_and_action():
    d = dec.decide(M.MINING, prof(MISSING, DUPS))
    assert d.action == Action.REDIRECT and [x.type for x in d.instruction.problems_to_fix] == \
        [P.MISSING_VALUES, P.DUPLICATES]
    assert msg.guidance_path(M.CLEANING, M.MINING) == "Nettoyage → Fouille"


def test_images_message():
    p = prof(Problem(type=P.BLUR, count=12, detail="12 images floues sur 200"))
    text = dec.decide(M.LABELING, p).message
    assert "Images floues : 12 image(s)" in text