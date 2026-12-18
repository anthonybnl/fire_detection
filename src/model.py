import time
from pathlib import Path

import matplotlib.pyplot as plt
import mlflow
import torch
from matplotlib import patches
from PIL import Image
from sklearn.metrics import (
    auc,
    classification_report,
    multilabel_confusion_matrix,
    roc_curve,
)
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import ResNet18_Weights, resnet18

BASE_DIR = Path(__file__).parents[1]

IMAGENET_MEAN, IMAGENET_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

eval_tf = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]
)

MODEL_PATH = BASE_DIR / "models"
RESNET_DIR = MODEL_PATH / "resnet18"
if not RESNET_DIR.exists():
    raise FileNotFoundError(f"ResNet directory not found: {RESNET_DIR}")

RESNET_WEIGHTS_FILE = RESNET_DIR / "resnet18_imagenet1k_v1.pth"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_resnet18(weights_file: Path = RESNET_WEIGHTS_FILE) -> nn.Module:
    """Charge ResNet18 pré-entraîné ImageNet.
    Si les poids existent en local : on les recharge ; sinon on les télécharge puis on les sauvegarde."""
    weights_file = Path(weights_file)
    if weights_file.exists():
        print(f"Chargement des poids ResNet18 depuis {weights_file}")
        model = resnet18(weights=None)
        state_dict = torch.load(weights_file, map_location="cpu", weights_only=True)
        model.load_state_dict(state_dict)
    else:
        print(f"Téléchargement des poids ResNet18 vers {weights_file} ...")
        model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        weights_file.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), weights_file)
    return model


class FireSmokeNet(nn.Module):
    """Backbone ResNet18 (.features) + MLP multi-label (.classifier)."""

    def __init__(
        self,
        n_classes: int = 2,
        skip_last: int = 0,
        hidden_dim: int = 256,
        dropout: float = 0.3,
    ):
        super().__init__()
        if skip_last not in (0, 1, 2):
            raise ValueError("skip_last doit valoir 0, 1 ou 2")
        self.skip_last = skip_last

        backbone = load_resnet18()
        # conv1, bn1, relu, maxpool, layer1, layer2, layer3, layer4  (on retire avgpool et fc)
        layers = list(backbone.children())[:-2]
        if skip_last > 0:
            layers = layers[:-skip_last]
        self.features = nn.Sequential(*layers)

        last_stage = layers[-1]  # un layerX = Sequential de BasicBlock
        in_features = last_stage[-1].conv2.out_channels

        # avec skip_last à 0, on est sur du (512, 7, 7)
        # avec skip_last à 1, on est sur du (256, 14, 14)

        print(f"in_features : {in_features}")

        self.set_features_trainable(False)

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),  # (512, 1, 1)
            nn.Flatten(),  # (512)
            nn.Linear(in_features, hidden_dim),  # (256)
            nn.ReLU(),  # inplace=True,
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_classes),  # logits bruts
        )

    def set_features_trainable(self, trainable: bool):
        self.freeze_features = not trainable
        for p in self.features.parameters():
            p.requires_grad = trainable

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_features:
            self.features.eval()  # BN figées : running stats + pas de maj, utilise celles d'ImageNet
        return self

    def forward(self, x):
        features = self.features(x)
        y = self.classifier(features)
        return y


def load_mon_super_model():

    model = FireSmokeNet(
        skip_last=0,
        hidden_dim=256,
        dropout=0.3,
    )
    model = model.to(DEVICE)

    model.classifier.load_state_dict(
        torch.load(
            MODEL_PATH / "fire_smoke_classification_10_epochs.pth", map_location=DEVICE
        )
    )

    model.eval()

    return model


def lancer_inference(model, image: Image.Image) -> list[bool]:
    tensor = eval_tf(image)
    tensor = torch.unsqueeze(tensor, 0).to(DEVICE)

    logits = model(tensor)
    pred = torch.sigmoid(logits)

    np_pred = pred.cpu().detach().numpy()
    np_pred_this_image = np_pred[0]

    [p_smoke, p_fire] = np_pred_this_image

    return [p_smoke, p_fire]
