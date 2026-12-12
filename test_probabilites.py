from PIL import Image
from moteur import charger, probabilites
import config as cf

def test_modele_sort_une_probabilite_par_classe():
    modele, classes = charger(cf.POIDS, cf.CLASSES)
    p = probabilites(modele, Image.new("RGB", (224, 224), "gray"))
    assert p.shape[0] == len(classes)
    assert abs(p.sum().item() - 1.0) < 1e-4