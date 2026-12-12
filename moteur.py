import json
import torch
import torch.nn as nn
from torchvision import models, transforms
import config as cf

PREPROCESS = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

def charger(chemin_poids, chemin_classes):
    with open(chemin_classes, encoding="utf-8") as f:
        class_to_idx = json.load(f)
    classes = {v: k for k, v in class_to_idx.items()}

    modele = models.resnet18()
    modele.fc = nn.Linear(512, len(classes))
    modele.load_state_dict(torch.load(chemin_poids, weights_only=True))
    modele.eval()
    return modele, classes

def probabilites(modele, image):
    x = PREPROCESS(image.convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        return torch.softmax(modele(x), dim=1).squeeze(0)

def decider(probas, classes, seuil_confiance=cf.SEUIL_CONFIANCE, seuil_marge=cf.SEUIL_MARGE):
    valeurs, indices = probas.topk(3)
    if valeurs[0].item() < seuil_confiance or valeurs[0].item() - valeurs[1].item() < seuil_marge:
        return {"Je ne sais pas": 1.0}
    return {classes[i.item()]: p.item() for p, i in zip(valeurs, indices)}