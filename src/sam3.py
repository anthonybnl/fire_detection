import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from sam3.model.sam3_image_processor import Sam3Processor
from sam3.model_builder import build_sam3_image_model

BASE_DIR = Path(__file__).parents[1]
MODEL_DIR = BASE_DIR / "models"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def load_sam3_model():
    model = build_sam3_image_model(
        bpe_path=str(MODEL_DIR / "sam3" / "bpe_simple_vocab_16e6.txt.gz"),
        checkpoint_path=str(MODEL_DIR / "sam3" / "sam3.pt"),
        load_from_HF=False,
        device=DEVICE,
    )

    processor = Sam3Processor(model, device=DEVICE)

    return processor

def _mask_to_polygons(mask, min_area=100):
    """Masque binaire (H, W) -> liste de polygones [[x, y], ...] en pixels."""
    mask = mask.astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polygons = []
    for c in contours:
        if cv2.contourArea(c) < min_area:  # on ignore les miettes
            continue
        eps = 0.002 * cv2.arcLength(c, True)  # simplification légère
        c = cv2.approxPolyDP(c, eps, True)
        if len(c) >= 3:
            polygons.append(c.reshape(-1, 2).tolist())
    return polygons


def inference(processor, image, labels=("smoke", "fire")):
    """
    Renvoie {"smoke": [polygone, ...], "fire": [polygone, ...]}
    avec polygone = [[x, y], ...] en pixels de `image`.
    Un prompt texte par label (SAM3 attend un groupe nominal simple).
    """
    inference_state = processor.set_image(image)  # encodage image fait une seule fois

    result = {"smoke": [], "fire": []}
    for label in labels:
        output = processor.set_text_prompt(state=inference_state, prompt=label)
        masks = output["masks"]  # (N, 1, H, W) bool, résolution native
        for m in masks.squeeze(1).cpu().numpy():
            result[label].extend(_mask_to_polygons(m))
    return result