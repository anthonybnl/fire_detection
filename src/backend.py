import io
import time
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi import FastAPI, File, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from src.model import load_mon_super_model, lancer_inference
from src.sam3 import load_sam3_model, inference as sam3_inference

BASE_DIR = Path(__file__).parent
VIDEO_DIR = BASE_DIR / "../videos"

THRESHOLD = 0.5  # seuil d'alerte (doit être le même que dans index.html)
SAM3_MAX_AGE_S = 3.0  # on n'affiche plus un contour plus vieux que ça

print(f"Chargement du modèle de classification ...")
my_classification_model = load_mon_super_model()

# partie SAM3
print(f"Chargmeent du modèle sam3, cela peut prendre du temps ...")
ENABLE_SAM3 = True  # passer à True quand get_contours() sera implémentée
sam3_model= load_sam3_model()


def get_proba(image: Image.Image) -> dict:
    """
    Entrée : `image` est une PIL.Image en mode "RGB" (3 canaux, uint8),
             à la résolution native de la vidéo (ex. 1280x720).
             C'est exactement ce que donnerait Image.open(...).convert("RGB")
             sur une photo : tu peux appliquer ton transform tel quel.

    Sortie : {"smoke": float, "fire": float}, probabilités entre 0 et 1.

    Exemple d'implémentation :
        x = transform(image).unsqueeze(0).to(device)       # (1, 3, H, W)
        with torch.inference_mode():
            p = torch.sigmoid(model(x))[0].tolist()        # multi-label -> sigmoid
        return {"smoke": p[0], "fire": p[1]}               # vérifie l'ordre de tes labels !
    """
    # raise NotImplementedError("Branche ton modèle dans get_proba()")

    # return {"smoke": 0.1, "fire": 0.1}

    [p_smoke, p_fire] = lancer_inference(my_classification_model, image)

    return {"smoke": p_smoke, "fire": p_fire}




def get_contours(image: Image.Image, labels: list[str]) -> dict:
    """
    BONUS SAM3 (étape 2). Appelée en tâche de fond, jamais dans la boucle principale.

    Entrée : `image` (PIL RGB, résolution native) et `labels`, sous-ensemble
             de ["smoke", "fire"] (les classes au-dessus du seuil).

    Sortie : {"smoke": [polygone, ...], "fire": [polygone, ...]}
             polygone = [[x, y], [x, y], ...] en pixels de `image`.

    Piste : masque SAM3 (prompt texte "smoke" / "fire") -> cv2.findContours
            -> cv2.approxPolyDP pour alléger -> liste de points.
    """
    t0 = time.time()
    contours = sam3_inference(sam3_model, image, labels)
    print(f"[SAM3] {time.time() - t0:.2f}s, "
          f"{len(contours['smoke'])} poly fumée, {len(contours['fire'])} poly feu")
    return contours


_executor = ThreadPoolExecutor(max_workers=1)  # une seule segmentation à la fois
_lock = threading.Lock()
_future = None  # segmentation en cours (ou None)
_last_seg = None  # dernier résultat terminé : {"smoke": [...], "fire": [...], "t": ...}


def _run_segmentation(image: Image.Image, labels: list[str]) -> None:
    global _last_seg
    try:
        contours = get_contours(image, labels)
        seg = {
            "smoke": contours.get("smoke", []),
            "fire": contours.get("fire", []),
            "t": time.time(),
        }
        with _lock:
            _last_seg = seg
    except Exception as e:  # une exception dans un thread est silencieuse sinon
        print(f"[SAM3] erreur : {e!r}")


def _handle_sam3(image: Image.Image, scores: dict) -> dict | None:
    """Lance une segmentation si besoin (sans attendre) et renvoie la dernière dispo."""
    global _future, _last_seg
    labels = [k for k, v in scores.items() if v > THRESHOLD]

    with _lock:
        if not labels:
            _last_seg = None  # plus d'alerte -> on efface
            return None
        if _future is None or _future.done():  # rien en cours -> on lance
            _future = _executor.submit(_run_segmentation, image, labels)
        seg = _last_seg

    if seg is None:
        return None
    age = time.time() - seg["t"]
    if age > SAM3_MAX_AGE_S:
        return None
    return {"smoke": seg["smoke"], "fire": seg["fire"], "age_ms": int(age * 1000)}


app = FastAPI()
app.mount("/videos", StaticFiles(directory=VIDEO_DIR), name="videos")


@app.get("/")
def index():
    return FileResponse(BASE_DIR / "index.html")


@app.post("/predict")
def predict(file: UploadFile = File(...)):
    image = Image.open(io.BytesIO(file.file.read())).convert("RGB")

    proba = get_proba(image)
    result = {"smoke": float(proba["smoke"]), "fire": float(proba["fire"])}

    if ENABLE_SAM3:
        seg = _handle_sam3(image, result)
        if seg is not None:
            result["sam3"] = seg

    return result
