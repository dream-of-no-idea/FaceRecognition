import os, cv2, json, random, requests, urllib.request, sqlite3
import numpy as np
import face_recognition
from datetime import datetime

API_KEY = "6uUhg6930Z2l_aSUZtshx65LxA7NgOMc"
API_SECRET = "hFvrKB8d6Q_z6bW4rT2oOI8_HHpU6Z3g"
FACEPP_DETECT_URL = "https://api-us.faceplusplus.com/facepp/v3/detect"
DB_PATH = "faces.db"


def init_db():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("""
    CREATE TABLE IF NOT EXISTS faces (
        id TEXT PRIMARY KEY,
        encoding TEXT,
        age INTEGER,
        gender TEXT,
        eyes TEXT,
        emotion TEXT,
        count INTEGER DEFAULT 1,
        created_at TEXT
    )
    """)
    conn.commit()
    return conn


def load_known_faces(conn):
    cur = conn.cursor()
    cur.execute("SELECT id, encoding, age, gender, eyes, count FROM faces WHERE encoding IS NOT NULL")
    known = []
    for face_id, enc_json, age, gender, eyes, count in cur.fetchall():
        try:
            enc = np.array(json.loads(enc_json))
            known.append((face_id, enc, age, gender, eyes, count))
        except:
            continue
    return known


def generate_id13(conn):
    cur = conn.cursor()
    while True:
        new_id = str(random.randint(10**12, 10**13 - 1))
        cur.execute("SELECT 1 FROM faces WHERE id = ?", (new_id,))
        if not cur.fetchone():
            return new_id


def save_face_to_db(conn, face_id, encoding, age, gender, eyes, emotion, count):
    cur = conn.cursor()
    enc_json = json.dumps(encoding.tolist()) if encoding is not None else None
    created_at = datetime.utcnow().isoformat()
    cur.execute("""
    INSERT INTO faces (id, encoding, age, gender, eyes, emotion, count, created_at)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    ON CONFLICT(id) DO UPDATE SET
        encoding=excluded.encoding,
        age=excluded.age,
        gender=excluded.gender,
        eyes=excluded.eyes,
        emotion=excluded.emotion,
        count=excluded.count,
        created_at=excluded.created_at
    """, (face_id, enc_json, age, gender, eyes, emotion, count, created_at))
    conn.commit()




def merge_encodings(old_enc, new_enc, count):
    return (old_enc * count + new_enc) / (count + 1)


def resize_for_facepp(path):
    """
    Redimensionează imaginea automat pentru a fi sub ~1.8 MB.
    Păstrează destulă rezoluție pentru detecții multiple.
    """
    import os
    img = cv2.imread(path)
    if img is None:
        return path
    size_mb = os.path.getsize(path) / (1024 * 1024)
    if size_mb <= 1.8:
        return path

    scale = 1.0
    while size_mb > 1.8 and scale > 0.2:
        scale -= 0.1
        new_w = int(img.shape[1] * scale)
        new_h = int(img.shape[0] * scale)
        resized = cv2.resize(img, (new_w, new_h))
        temp_path = "temp_resized.jpg"
        cv2.imwrite(temp_path, resized, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        size_mb = os.path.getsize(temp_path) / (1024 * 1024)
    print(f"[INFO] Imagine redimensionată la {scale*100:.0f}% ({size_mb:.2f} MB)")
    return temp_path



def draw_text(img, bbox, lines):
    x, y, w, h = bbox
    ih, iw = img.shape[:2]
    pad = 6
    font = cv2.FONT_HERSHEY_SIMPLEX
    thick = 2
    base_scale = 0.8
    min_scale = 0.5

    def measure_lines(scale):
        blocks = []
        max_w = 0
        total_h = 0
        for line in lines:
            (tw, th), _ = cv2.getTextSize(line, font, scale, thick)
            blocks.append((line, tw, th))
            max_w = max(max_w, tw)
            total_h += th + pad
        return blocks, max_w, total_h

    blocks, max_w, total_h = measure_lines(base_scale)
    scale = base_scale
    while (max_w > iw - 10 or total_h > ih - 20) and scale > min_scale:
        scale = round(scale - 0.05, 2)
        blocks, max_w, total_h = measure_lines(scale)

    def clamp_x(cx):
        cx = int(cx)
        if cx < 5: cx = 5
        if cx + max_w > iw - 5:
            cx = max(5, iw - max_w - 5)
        return cx

    pos = None
    top_y = y - total_h - pad
    if top_y >= 10:
        pos = "top"
        start_x = clamp_x(x + (w - max_w) // 2)
        start_y = top_y
    else:
        bottom_y = y + h + pad
        if bottom_y + total_h <= ih - 10:
            pos = "bottom"
            start_x = clamp_x(x + (w - max_w) // 2)
            start_y = bottom_y
        else:
            left_x = x - max_w - pad
            if left_x >= 5:
                pos = "left"
                start_x = clamp_x(left_x)
                start_y = max(10, y + (h - total_h) // 2)
            else:
                right_x = x + w + pad
                if right_x + max_w <= iw - 5:
                    pos = "right"
                    start_x = clamp_x(right_x)
                    start_y = max(10, y + (h - total_h) // 2)
                else:
                    pos = "vertical"

    overlay = img.copy()
    if pos in ["top", "bottom", "left", "right"]:
        cv2.rectangle(overlay, (start_x - pad, start_y - pad),
                      (start_x + max_w + pad, start_y + total_h + pad), (0, 0, 0), -1)
    alpha = 0.5
    img[:] = cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0)

    if pos == "vertical":
        col_x = min(iw - 10, x + w + pad)
        curr_y = max(10, y)
        for line in lines:
            for ch in line:
                if curr_y > ih - 10:
                    break
                cv2.putText(img, ch, (col_x, curr_y), font, max(scale, 0.35), (0, 0, 255), thick, cv2.LINE_AA)
                curr_y += int(14)
            curr_y += int(8)
        return

    y_cursor = start_y
    for line, tw, th in blocks:
        y_cursor += th
        cv2.putText(img, line, (start_x, y_cursor), font, scale, (0, 0, 255), thick, cv2.LINE_AA)
        y_cursor += pad



def approximate_eye_color(face, img):
    try:
        landmark = face.get('landmark', {})
        l = landmark.get('left_eye_center'); r = landmark.get('right_eye_center')
        if not l or not r: return "Unknown"
        h, w, _ = img.shape
        lx, ly, rx, ry = int(l['x'] * w), int(l['y'] * h), int(r['x'] * w), int(r['y'] * h)
        crop = img[max(0, ly - 5):ly + 5, max(0, lx - 5):lx + 5]
        if crop.size == 0: return "Unknown"
        avg = np.mean(crop.reshape(-1, 3), axis=0)
        b, g, r = avg
        if b > 100 and r < 80: return "Blue"
        if g > 100: return "Green"
        if r < 80 and g < 80: return "Brown/Black"
        return "Unknown"
    except:
        return "Unknown"



def adaptive_compare(new_enc, new_age, new_gender, new_eyes, face_ratio, known_faces):
    if new_enc is None:
        return None, 0.0, False
    best_id, best_sim, falsif = None, 0.0, False
    for face_id, old_enc, old_age, old_gender, old_eyes, count in known_faces:
        dist = np.linalg.norm(new_enc - old_enc)
        sim = max(0.0, (1.0 - dist)) * 100.0
        if face_ratio < 0.08:
            sim *= 0.9
            min_threshold = 75.0
        else:
            min_threshold = 65.0
        same_gender = (new_gender == old_gender) or (old_gender == "Unknown") or (new_gender == "Unknown")
        if not same_gender:
            if sim >= 80.0:
                falsif = True
            continue
        similar_age = True
        if new_age and old_age:
            similar_age = abs(new_age - old_age) <= 7
        if not similar_age:
            continue
        eyes_match = (new_eyes == old_eyes) or "Unknown" in (new_eyes, old_eyes)
        if not eyes_match:
            continue
        if sim >= min_threshold and sim > best_sim:
            best_id, best_sim = face_id, sim
    return best_id, best_sim, falsif



def main():
    conn = init_db()
    known = load_known_faces(conn)

    src = input("Alege imaginea (folder sau link): ").strip()
    is_temp = False
    if src.lower() == "folder":
        files = [f for f in os.listdir("images") if f.lower().endswith((".jpg", ".jpeg", ".png", ".jfif", ".webp"))]
        if not files:
            print("Nu s-au găsit imagini în folderul 'images'.")
            return
        print(f"\n{len(files)} imagini găsite în folder:\n")
        for i, f in enumerate(files):
            print(f"{i + 1}. {f}")
        idx = int(input("Alege număr: ")) - 1
        path = os.path.join("images", files[idx])
    elif src.startswith("http"):
        path = "temp_img.jpg"; urllib.request.urlretrieve(src, path); is_temp = True
    else:
        path = src
    if not os.path.exists(path):
        print("Fișierul nu există."); return

    safe_path = resize_for_facepp(path)

    img = cv2.imread(safe_path)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    ih, iw = img.shape[:2]

    try:
        files_payload = {'image_file': open(safe_path, 'rb')}
        data = {'api_key': API_KEY, 'api_secret': API_SECRET, 'return_landmark': 1, 'return_attributes': 'age,gender,emotion'}
        resp = requests.post(FACEPP_DETECT_URL, data=data, files=files_payload, timeout=15)
        files_payload['image_file'].close()
        if resp.status_code != 200:
            print("Eroare API Face++:", resp.status_code, resp.text)
            return
        faces_json = resp.json()
    except Exception as e:
        print("Eroare la conexiune Face++:", e)
        return

    faces = faces_json.get("faces", [])
    if not faces:
        print("Nicio față găsită."); return

    for face in faces:
        rect = face["face_rectangle"]
        x, y, w, h = int(rect["left"]), int(rect["top"]), int(rect["width"]), int(rect["height"])
        fr_box = [(y, x+w, y+h, x)]
        encs = face_recognition.face_encodings(rgb, fr_box)
        encoding = encs[0] if encs else None

        attrs = face["attributes"]
        age = attrs.get("age", {}).get("value", None)
        gender = attrs.get("gender", {}).get("value", "Unknown")
        emotions = attrs.get("emotion", {})
        dominant_emotion = max(emotions, key=emotions.get) if emotions else "Unknown"
        eyes = approximate_eye_color(face, img)
        ratio = w / iw

        match_id, sim, falsif = adaptive_compare(encoding, age, gender, eyes, ratio, known)
        alert = ""
        if match_id:
            for i, (fid, old_enc, old_age, old_gen, old_eyes, count) in enumerate(known):
                if fid == match_id:
                    new_enc = merge_encodings(old_enc, encoding, count)
                    new_count = count + 1
                    save_face_to_db(conn, fid, new_enc, age, gender, eyes, dominant_emotion, new_count)
                    known[i] = (fid, new_enc, age, gender, eyes, new_count)
                    alert = f"{sim:.1f}% asemănare"
                    print(f"Recunoaștere: {sim:.1f}% asemănare cu ID {fid}")
                    break
        elif falsif:
            face_id = generate_id13(conn)
            alert = f"Falsificare: {sim:.1f}%"
            save_face_to_db(conn, face_id, encoding, age, gender, eyes, dominant_emotion, 1)
            known.append((face_id, encoding, age, gender, eyes, 1))
            print(f" Falsificare detectată: {sim:.1f}% asemănare")
        else:
            face_id = generate_id13(conn)
            save_face_to_db(conn, face_id, encoding, age, gender, eyes, dominant_emotion, 1)
            known.append((face_id, encoding, age, gender, eyes, 1))
            alert = f"Nou ID {face_id}"
            print(f" Față nouă înregistrată cu ID {face_id}")

        cv2.rectangle(img, (x, y), (x+w, y+h), (0, 0, 255), 2)
        draw_text(img, (x, y, w, h), [alert, f"Age:{age}", f"Gender:{gender}", f"Eyes:{eyes}", f"Emotion:{dominant_emotion}"])

    cv2.imwrite("images/img_person_marked.jpg", img)
    print("Imagine salvată în images/img_person_marked.jpg")
    conn.close()
    if is_temp and os.path.exists(path): os.remove(path)
    if os.path.exists("temp_resized.jpg"): os.remove("temp_resized.jpg")


if __name__ == "__main__":
    main()