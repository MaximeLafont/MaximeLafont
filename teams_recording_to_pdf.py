"""
Télécharge un enregistrement Teams (MP4) puis génère un PDF
à partir des captures d'écran pertinentes prises toutes les 5 secondes.
La logique initiale est conservée (même extraction et génération de PDF)
mais le filtrage des images a été renforcé pour éviter les pages floues
ou blanches et limiter les doublons.
"""

import os
import re
import requests
import cv2
import numpy as np
from PIL import Image
from io import BytesIO
from skimage.metrics import structural_similarity as ssim
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader

# =========================
# 1) TÉLÉCHARGER LA VIDÉO
# =========================

USER_ID = "Max"  # ← À personnaliser
ACCESS_TOKEN = "TON_TOKEN_ICI"  # ← À personnaliser

HEADERS = {"Authorization": f"Bearer {ACCESS_TOKEN}"}


def sanitize_filename(name: str) -> str:
    clean = re.sub(r'[\\/:*?"<>|]', "-", name).strip()
    if not clean.lower().endswith(".mp4"):
        clean += ".mp4"
    return clean


def download_recording(user_id: str = USER_ID, recording_index: int = 4) -> str:
    """Télécharge le MP4 de la réunion spécifiée et renvoie son chemin local."""
    pairs = requests.get(
        f"https://graph.microsoft.com/v1.0/users/{user_id}/onlineMeetings/"
        f"getAllRecordings(meetingOrganizerUserId='{user_id}')",
        headers=HEADERS,
    ).json()["value"]

    rec = pairs[recording_index]
    recording_url = rec["recordingContentUrl"]

    item_meta_url = recording_url.replace("/content", "")
    meta = requests.get(item_meta_url, headers=HEADERS).json()
    file_name = sanitize_filename(meta.get("name", "teams_meeting_recording.mp4"))

    response = requests.get(
        recording_url,
        headers={**HEADERS, "Accept": "video/mp4"},
        stream=True,
    )
    response.raise_for_status()

    with open(file_name, "wb") as file:
        for chunk in response.iter_content(8192):
            if chunk:
                file.write(chunk)

    print("✅ MP4 téléchargé:", file_name)
    return file_name


# =========================
# 2) GÉNÉRER LE PDF
# =========================

EVERY_SECONDS = 5
SSIM_THRESHOLD = 0.9
MIN_TEXT_EDGE_SCORE = 0.02
BLUR_THRESHOLD = 160.0
BLANK_MEAN_MIN = 240
BLANK_STD_MAX = 18


def frame_edge_score(gray: np.ndarray) -> float:
    edges = cv2.Canny(gray, 50, 150)
    return edges.mean() / 255.0


def is_blurry(gray: np.ndarray, threshold: float = BLUR_THRESHOLD) -> bool:
    """Détecte le flou via la variance du Laplacien."""
    return cv2.Laplacian(gray, cv2.CV_64F).var() < threshold


def is_mostly_blank(gray: np.ndarray) -> bool:
    """Écarte les écrans très clairs / vides (pages blanches, transitions)."""
    mean = float(gray.mean())
    std = float(gray.std())
    bright_ratio = float((gray > 245).mean())
    return (mean > BLANK_MEAN_MIN and std < BLANK_STD_MAX) or bright_ratio > 0.6


def has_enough_structure(gray: np.ndarray) -> bool:
    """Vérifie qu'il y a du contenu (bords/texte) sur l'image."""
    return frame_edge_score(gray) >= MIN_TEXT_EDGE_SCORE


def extract_frames_to_pdf(video_path: str, pdf_path: str) -> None:
    c = canvas.Canvas(pdf_path, pagesize=A4)

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    step = int(fps * EVERY_SECONDS)

    prev_kept_gray = None
    idx = 0
    kept = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        if idx % step != 0:
            idx += 1
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if is_mostly_blank(gray):
            idx += 1
            continue

        if is_blurry(gray):
            idx += 1
            continue

        if not has_enough_structure(gray):
            idx += 1
            continue

        if prev_kept_gray is not None:
            similarity = ssim(prev_kept_gray, gray)
            if similarity >= SSIM_THRESHOLD:
                idx += 1
                continue

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)

        img_io = BytesIO()
        img.save(img_io, format="PNG")
        img_io.seek(0)

        img_width, img_height = img.size

        # Ajustement de la page à la taille de l'image pour conserver la qualité.
        c.setPageSize((img_width, img_height))
        c.drawImage(ImageReader(img_io), 0, 0, img_width, img_height)
        c.showPage()

        prev_kept_gray = gray
        kept += 1
        idx += 1

    cap.release()

    if kept == 0:
        raise SystemExit("❌ Aucune image gardée → PDF non créé.")

    c.save()
    print("✅ PDF créé:", pdf_path)


def main():
    video_path = download_recording()
    pdf_path = f"{os.path.splitext(video_path)[0]}_screenshares.pdf"
    extract_frames_to_pdf(video_path, pdf_path)


if __name__ == "__main__":
    main()
