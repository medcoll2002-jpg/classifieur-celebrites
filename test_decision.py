import torch
from moteur import decider

CLASSES = {0: "Brad Pitt", 1: "Tom Cruise", 2: "Will Smith"}

def probas(*valeurs):
    """Fabrique un vecteur de probabilités à partir de valeurs fixées."""
    return torch.tensor(valeurs, dtype=torch.float32)

def test_reponse_nette_renvoie_la_personne_en_premier():
    res = decider(probas(0.90, 0.05, 0.05), CLASSES)
    assert list(res)[0] == "Brad Pitt"

def test_confiance_faible_renvoie_je_ne_sais_pas():
    res = decider(probas(0.30, 0.25, 0.45), CLASSES)
    assert res == {"Je ne sais pas": 1.0}

def test_marge_faible_renvoie_je_ne_sais_pas():
    # confiance correcte (0,55) mais presque égale à la deuxième (0,50)
    res = decider(probas(0.55, 0.50, 0.00), CLASSES)
    assert res == {"Je ne sais pas": 1.0}

def test_seuils_personnalises():
    res = decider(probas(0.60, 0.10, 0.30), CLASSES,
                  seuil_confiance=0.70, seuil_marge=0.15)
    assert res == {"Je ne sais pas": 1.0}