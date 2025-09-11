import cv2
import face_recognition
import mediapipe as mp
import os
import urllib.request
import requests
import uuid
import numpy as np

API_KEY = "6uUhg6930Z2l_aSUZtshx65LxA7NgOMc"
API_SECRET = "hFvrKB8d6Q_z6bW4rT2oOI8_HHpU6Z3g"
FACEPP_DETECT_URL = "https://api-us.faceplusplus.com/facepp/v3/detect"

def approximate_eye_color(face, img):
    try:
        landmark = face.get('landmark', {})
        left_eye = landmark.get('left_eye_center')
        right_eye = landmark.get('right_eye_center')
        if not left_eye or not right_eye:
            return "Unknown"

        h, w, _ = img.shape
        x1, y1 = int(left_eye.get('x',0) * w), int(left_eye.get('y',0) * h)
        x2, y2 = int(right_eye.get('x',0) * w), int(right_eye.get('y',0) * h)
        eye_size = 5
        left_crop = img[max(0, y1 - eye_size):y1 + eye_size, max(0, x1 - eye_size):x1 + eye_size]
        right_crop = img[max(0, y2 - eye_size):y2 + eye_size, max(0, x2 - eye_size):x2 + eye_size]

        if left_crop.size == 0 or right_crop.size == 0:
            return "Unknown"

        avg_color = np.mean(np.vstack([left_crop.reshape(-1, 3), right_crop.reshape(-1, 3)]), axis=0)
        b, g, r = avg_color

        if b > 100 and g < 80 and r < 80:
            return "Blue"
        elif g > 100 and b < 80 and r < 80:
            return "Green"
        elif r < 80 and g < 80 and b < 80:
            return "Brown/Black"
        else:
            return "Unknown"
    except:
        return "Unknown"

choosing = input(
    "Choose image from: folder (must include images/) or link (must include https:// or http://): "
).strip()

if choosing.startswith("http://") or choosing.startswith("https://"):
    tmp_path = "temp_image.jpg"
    urllib.request.urlretrieve(choosing, tmp_path)
    image_path = tmp_path
elif choosing.lower() == "folder":
    print("\nImagini disponibile în folderul images/: ")
    image_files = [f for f in os.listdir("images") if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    for idx, file in enumerate(image_files):
        print(f"{idx + 1}. {file}")
    try:
        index = int(input("\nAlege numărul imaginii: ")) - 1
        image_path = f"images/{image_files[index]}"
    except (ValueError, IndexError):
        print("Alegere invalidă.")
        exit()
else:
    image_path = choosing

img = cv2.imread(image_path)
if img is None:
    print("Nu s-a putut încărca imaginea.")
    exit()

image_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

face_locations = face_recognition.face_locations(image_rgb)
for (top, right, bottom, left) in face_locations:
    cv2.rectangle(img, (left, top), (right, bottom), (108, 2, 161), 2)

mp_face_detection = mp.solutions.face_detection
with mp_face_detection.FaceDetection(min_detection_confidence=0.6) as detector:
    results = detector.process(image_rgb)
    ih, iw, _ = img.shape
    if results.detections:
        for detection in results.detections:
            bboxC = detection.location_data.relative_bounding_box
            x, y, w, h = int(bboxC.xmin * iw), int(bboxC.ymin * ih), int(bboxC.width * iw), int(bboxC.height * ih)
            cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)

files = {'image_file': open(image_path, 'rb')}
data = {
    'api_key': API_KEY,
    'api_secret': API_SECRET,
    'return_landmark': 1,
    "return_attributes": "gender,age,emotion"
}

response = requests.post(FACEPP_DETECT_URL, data=data, files=files)

if response.status_code == 200:
    res_json = response.json()
    faces = res_json.get("faces", [])
    if not faces:
        print("Nu au fost detectate fețe de către Face++.")
    for face in faces:
        rect = face.get("face_rectangle", {})
        x, y, w, h = rect.get("left", 0), rect.get("top", 0), rect.get("width", 0), rect.get("height", 0)

        face_id = str(uuid.uuid4())[:8]

        attrs = face.get("attributes", {})
        age = attrs.get("age", {}).get("value", "Unknown")
        gender = attrs.get("gender", {}).get("value", "Unknown")
        emotions = attrs.get("emotion", {})
        dominant_emotion = max(emotions, key=emotions.get) if emotions else "Unknown"

        eye_color = approximate_eye_color(face, img)

        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 0, 255), 2)

        text_lines = [
            f"ID: {face_id}",
            f"Age: {age}",
            f"Gender: {gender}",
            f"Eyes: {eye_color}",
            f"Emotion: {dominant_emotion}"
        ]

        for i, line in enumerate(text_lines):
            cv2.putText(img, line, (x, y - 10 - i * 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

else:
    print(f"Eroare la API Face++: {response.status_code}")
    print(response.text)

cv2.imwrite("images/img_person_marked.jpg", img)

if choosing.startswith("http://") or choosing.startswith("https://"):
    if os.path.exists(tmp_path):
        os.remove(tmp_path)

print("Imaginea procesată a fost salvată în images/img_person_marked.jpg")
