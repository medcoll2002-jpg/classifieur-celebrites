# Classifieur de célébrités

Application de reconnaissance de personnes à partir d'une photo. Un ResNet-18 pré-entraîné sur ImageNet est affiné (fine-tuning) sur un jeu de photos de 17 célébrités. L'interface web, réalisée avec Gradio, affiche les personnes les plus probables, ou répond « Je ne sais pas » quand le modèle hésite.

## Fonctionnalités

- **Transfer learning** : ResNet-18 pré-entraîné, dont toutes les couches sont adaptées aux visages.
- **Rejet des cas incertains** : une réponse n'est donnée que si la confiance et la marge entre les deux premières réponses dépassent des seuils.
- **Interface web** : une photo en entrée, les trois personnes les plus probables en sortie.
- **Tests automatiques** : vérification de la logique de décision et du format du modèle avec pytest.

## Résultats

| Jeu de test | Précision |
|---|---|
| Test (après fine-tuning) | 85,6 % |

Le modèle a été évalué sur 10 % des images, tirées au hasard et non utilisées pour l'entraînement ni pour le choix de la meilleure époque.

## Structure du projet

```
.
├── config.py            # chemins des fichiers et seuils de décision
├── moteur.py            # chargement du modèle, prétraitement, décision
├── web.py               # interface web Gradio
├── test_decision.py     # tests de la logique de décision
├── test_probabilites.py # test du format de sortie du modèle
├── requirements.txt     # bibliothèques nécessaires
└── modeles/
    ├── celebrity_finetune.pt   # poids du modèle entraîné
    └── classes_celebrity.json  # correspondance nom ↔ numéro de classe
```

## Installation

Les versions testées sont indiquées dans `requirements.txt`. Il est recommandé d'utiliser un environnement virtuel.

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
source .venv/bin/activate     # Mac / Linux

pip install -r requirements.txt
```

## Lancer l'application

```bash
python web.py
```

Ouvrez ensuite l'adresse affichée dans le terminal (généralement `http://127.0.0.1:7860`) et envoyez une photo.

## Lancer les tests

```bash
pytest -v
```

## Seuils de décision

Les seuils sont définis dans `config.py` :

- `SEUIL_CONFIANCE` : confiance minimale de la première réponse (0,50 par défaut).
- `SEUIL_MARGE` : écart minimal entre la première et la deuxième réponse (0,15 par défaut).

Si l'un de ces deux seuils n'est pas atteint, l'application répond « Je ne sais pas ».

## Limites

- Le modèle ne reconnaît que les 17 personnes de sa liste. Une personne absente de la liste reçoit quand même une réponse, sauf si le seuil la rejette.
- La reconnaissance est moins fiable sur les profils, les photos floues, les visages petits ou mal éclairés.
- Les performances sont mesurées sur un jeu de test limité ; elles ne se généralisent pas forcément à d'autres photos.

## Confidentialité et usage

Ce projet traite des photos de personnes réelles. Il ne doit être utilisé que sur des photos dont vous avez le droit de vous servir, et dans le respect de la vie privée des personnes concernées. Les jeux de données d'images ne sont pas inclus dans ce dépôt.

## Licence

Voir le fichier [LICENSE](LICENSE).