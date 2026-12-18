# Fire Detection

Projet de détection des incendies.

## Notebooks

- [`01_geo_data.ipynb`](src/01_geo_data.ipynb) : Exploration des données géographiques (routes et caméra de la région de Bordeaux)
- [`02_sam3.ipynb`](src/02_sam3.ipynb) : Détection des incendies (feu et fumée) à l'aide du modèle SAM3
- [`03_explore_data.ipynb`](src/03_explore_data.ipynb) : Analyse exploratoire des données d'incendie (feu et fumée) - DFireDataset
- [`04_cnn_classification.ipynb`](src/04_cnn_classification.ipynb) : Classification des images d'incendie (feu et fumée) à l'aide d'un réseau de neurones convolutionnel (CNN) basé sur ResNet

## Entraînement du modèle de classification

### Intérêt

Des modèles comme SAM3 permettent de faire directement de la détection (contour), mais ils ont un prix : le temps d'inférence peut être élevé (sur mon GPU environ 1,2 seconde par image)

Un réseau "simple" de classification permet de rapidement répondre à la question : "il y a t'il de la fumée ou du feu ?"

Le modèle entraîné ici répond à cette question en quelques milliseconde (~ 25ms par image), soit ~50x plus rapidement.

Un modèle de détection peut ensuite être lancé si jamais la réponse est positive.

Poids final du modèle : **45 Mo**

### Architecture du modèle

- backbone : ResNet18 (**transfer learning**)

Entrée : images RGB de taille 224x224 (tensor shape : `(3, 224, 224)`)  
Sortie : features extraites (tensor shape : `(512, 7, 7)`)

- classification head : réseau fully connected (FC)

`AdaptiveAvgPool2d` et `Flatten` de la sortie du backbone (suite de l'architecture ResNet18)
Une couche cachée de taille 256  
Sortie : prédiction des classes (deux logits : `(2,)`, correspondant aux classes `fumée` et `feu`)

### Dataset

Le dataset utilisé est le `DFireDataset`, qui contient des images d'incendie (feu et fumée) annotées.

- entraînemennt : 17221 images
- test : 4306

Répartition des classes pour l'entraînement :

- nombre d'image sans feu ni fumée : 7833 soit 45.49%
- nombre de fumées (sans feux): 4681 soit 5.48%
- nombre de feux (sans fumée): 944 soit 27.18%
- nombre de feux et fumées : 3763 soit 21.85%

### Entraînement

Entraînement réalisé sur 10 époques, avec GPU (temps d'entraîenemnt : 6 minutes).

```json
{
    "epochs": 10,
    "device": "cuda",
    "optimizer": "AdamW",
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "batch_size": 32,
    "hidden_dim": 256,
    "dropout": 0.3
}
```

### Courbes d'entraînement

#### train loss

![train_loss](docs/images/train_loss.png)

#### val loss

![val_loss](docs/images/val_loss.png)

#### val accuracy

![val_accuracy](docs/images/val_accuracy.png)

#### val precision

![val_precision](docs/images/val_precision.png)

#### val recall

![val_recall](docs/images/val_recall.png)

#### val f1

![val_f1](docs/images/val_f1.png)

### Métriques finales

Classification report :

![classification_report](docs/images/classification_report.png)

| Métrique  | Score  |
| --------- | ------ |
| accuracy  | 92,06% |
| precision | 89,27% |
| recall    | 89,33% |
| f1 score  | 89,30% |

ROC AUC :

![roc_auc](docs/images/roc_auc.png)
