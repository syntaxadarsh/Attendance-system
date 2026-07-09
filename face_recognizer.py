import cv2
import json
import os

if __name__ == "__main__":

    
    if not os.path.exists("trainer.yml"):
        raise Exception(
            "trainer.yml not found. Run face_train.py first."
        )

    
    if not os.path.exists("names.json"):
        raise Exception(
            "names.json not found."
        )

    
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read("trainer.yml")

    
    cascade_path = (
        cv2.data.haarcascades +
        "haarcascade_frontalface_default.xml"
    )

    faceCascade = cv2.CascadeClassifier(cascade_path)

    if faceCascade.empty():
        raise Exception(
            f"Could not load Haar Cascade:\n{cascade_path}"
        )

    
    with open("names.json", "r", encoding="utf-8") as f:
        names = json.load(f)

    
    cam = cv2.VideoCapture(0)

    if not cam.isOpened():
        raise Exception("Could not access webcam")

    cam.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    font = cv2.FONT_HERSHEY_SIMPLEX

    minW = 0.1 * cam.get(cv2.CAP_PROP_FRAME_WIDTH)
    minH = 0.1 * cam.get(cv2.CAP_PROP_FRAME_HEIGHT)

    print("[INFO] Face Recognition Started")

    while True:

        ret, img = cam.read()

        if not ret:
            print("Failed to capture frame")
            continue

        gray = cv2.cvtColor(
            img,
            cv2.COLOR_BGR2GRAY
        )

        faces = faceCascade.detectMultiScale(
            gray,
            scaleFactor=1.2,
            minNeighbors=5,
            minSize=(int(minW), int(minH))
        )

        for (x, y, w, h) in faces:

            cv2.rectangle(
                img,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                2
            )

            face_id, confidence = recognizer.predict(
                gray[y:y+h, x:x+w]
            )

            
            if confidence < 70:

                name = names.get(
                    str(face_id),
                    "Unknown"
                )

                confidence_text = (
                    f"{round(100 - confidence)}%"
                )

            else:

                name = "Unknown"
                confidence_text = "N/A"

            cv2.putText(
                img,
                name,
                (x + 5, y - 5),
                font,
                1,
                (255, 255, 255),
                2
            )

            cv2.putText(
                img,
                confidence_text,
                (x + 5, y + h - 5),
                font,
                0.8,
                (255, 255, 0),
                2
            )

        cv2.imshow(
            "Face Recognition",
            img
        )

        key = cv2.waitKey(10) & 0xFF

        if key == 27:  # ESC
            break

    print("[INFO] Exiting Program")

    cam.release()
    cv2.destroyAllWindows()
