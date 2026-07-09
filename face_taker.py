import cv2
import os
import json


def create_directory(directory):
    """Create directory if it doesn't exist."""
    if not os.path.exists(directory):
        os.makedirs(directory)


def get_face_id(directory):
    """Get the next available face ID."""
    user_ids = []

    for filename in os.listdir(directory):
        try:
            parts = filename.split("-")
            if len(parts) >= 3:
                user_ids.append(int(parts[1]))
        except (ValueError, IndexError):
            continue

    if not user_ids:
        return 1

    return max(user_ids) + 1


def save_name(face_id, face_name, filename):
    """Save face ID and name to JSON."""
    data = {}

    if os.path.exists(filename):
        try:
            with open(filename, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            data = {}

    data[str(face_id)] = face_name

    with open(filename, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)


if __name__ == "__main__":

    directory = "images"
    names_json_filename = "names.json"

    
    create_directory(directory)

    
    cascade_path = (
        cv2.data.haarcascades +
        "haarcascade_frontalface_default.xml"
    )

    faceCascade = cv2.CascadeClassifier(cascade_path)

    if faceCascade.empty():
        raise Exception(
            f"Failed to load Haar Cascade:\n{cascade_path}"
        )

    
    cam = cv2.VideoCapture(0)

    if not cam.isOpened():
        raise Exception("Could not open webcam")

    
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    face_name = input(
        "\nEnter user name and press <return> --> "
    )

    face_id = get_face_id(directory)

    save_name(
        face_id,
        face_name,
        names_json_filename
    )

    print(
        "\n[INFO] Initializing face capture. "
        "Look at the camera and wait..."
    )

    count = 0

    while True:

        ret, img = cam.read()

        if not ret:
            print("[ERROR] Failed to capture frame.")
            continue

        gray = cv2.cvtColor(
            img,
            cv2.COLOR_BGR2GRAY
        )

        faces = faceCascade.detectMultiScale(
            gray,
            scaleFactor=1.3,
            minNeighbors=5,
            minSize=(30, 30)
        )

        for (x, y, w, h) in faces:

            cv2.rectangle(
                img,
                (x, y),
                (x + w, y + h),
                (255, 0, 0),
                2
            )

            count += 1

            face_img = gray[y:y + h, x:x + w]

            image_path = os.path.join(
                directory,
                f"User-{face_id}-{count}.jpg"
            )

            cv2.imwrite(
                image_path,
                face_img
            )

            cv2.putText(
                img,
                f"Samples: {count}/30",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

        cv2.imshow(
            "Face Capture",
            img
        )

        key = cv2.waitKey(1) & 0xFF

        # ESC key
        if key == 27:
            break

        # Stop after 30 samples
        if count >= 30:
            break

    print(
        f"\n[INFO] Successfully captured {count} face samples."
    )

    cam.release()
    cv2.destroyAllWindows()

    print("[INFO] Program finished.")
