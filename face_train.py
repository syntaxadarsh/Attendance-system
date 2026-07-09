import cv2
import numpy as np
from PIL import Image
import os


cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
detector = cv2.CascadeClassifier(cascade_path)

if detector.empty():
    raise Exception("Could not load Haar Cascade file")


def getImagesAndLabels(path):
    faceSamples = []
    ids = []

    imagePaths = [
        os.path.join(path, f)
        for f in os.listdir(path)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ]

    for imagePath in imagePaths:
        try:
            
            PIL_img = Image.open(imagePath).convert("L")
            img_numpy = np.array(PIL_img, "uint8")

            
            
            filename = os.path.basename(imagePath)
            user_id = int(filename.split("-")[1])

            faces = detector.detectMultiScale(
                img_numpy,
                scaleFactor=1.1,
                minNeighbors=5
            )

            
            if len(faces) == 0:
                faceSamples.append(img_numpy)
                ids.append(user_id)

            for (x, y, w, h) in faces:
                faceSamples.append(img_numpy[y:y+h, x:x+w])
                ids.append(user_id)

        except Exception as e:
            print(f"Skipping {imagePath}: {e}")

    return faceSamples, ids


if __name__ == "__main__":

    image_dir = "images"

    if not os.path.exists(image_dir):
        raise Exception("images folder not found")

    
    if not hasattr(cv2, "face"):
        raise Exception(
            "cv2.face module not found.\n"
            "Install: pip install opencv-contrib-python"
        )

    recognizer = cv2.face.LBPHFaceRecognizer_create()

    print("\n[INFO] Training faces...")

    faces, ids = getImagesAndLabels(image_dir)

    if len(faces) == 0:
        raise Exception(
            "No face samples found in images folder."
        )

    recognizer.train(faces, np.array(ids))
    recognizer.write("trainer.yml")

    print(
        f"\n[INFO] Training complete. "
        f"{len(np.unique(ids))} persons trained."
    )

    print("[INFO] Model saved as trainer.yml")