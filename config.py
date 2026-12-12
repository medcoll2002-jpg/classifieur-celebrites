from pathlib import Path

RACINE = Path(__file__).parent
POIDS = RACINE / "modeles" / "celebrity_finetune.pt"
CLASSES = RACINE / "modeles" / "classes_celebrity.json"
SEUIL_CONFIANCE = 0.50
SEUIL_MARGE = 0.15