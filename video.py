import os
import cv2
import time
import uuid
import numpy as np
import json
import sqlite3
from datetime import datetime

import mediapipe as mp
from insightface.app import FaceAnalysis
import random  # <--- Added for robust ID generation

print("mediapipe is loaded from:", mp.__file__)
print("mediapipe dir:", dir(mp))

DB_PATH = "faces.db"
LOG_PATH = "file_log_of_performance.txt"

VIDEO_ALERT_THRESHOLD = 60.0
LEARN_IMMEDIATE_THRESHOLD = 80.0
LEARN_CAUTIOUS_LOW = 65.0
LEARN_CAUTIOUS_HIGH = 80.0
CAUTIOUS_CONFIRM_WINDOW = 10.0
CAUTIOUS_REQUIRED_COUNT = 3
CAUTIOUS_WEIGHT = 0.2

SCALES = [1.0, 0.75, 0.5, 0.4]

def write_log(line):
    ts = datetime.utcnow().isoformat()
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(f"[{ts}] {line}\n")

def load_known_faces_from_db(db_path=DB_PATH):
    known = []
    if not os.path.exists(db_path):
        return known
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    try:
        cur.execute("SELECT id, encoding, age, gender, eyes, count FROM faces WHERE encoding IS NOT NULL")
        rows = cur.fetchall()
        for face_id, enc_json, age, gender, eyes, count in rows:
            try:
                enc = np.array(json.loads(enc_json))
                known.append((face_id, enc, age, gender, eyes, count))
            except Exception:
                continue
    finally:
        conn.close()
    return known

def upsert_face_db(face_id, encoding, age, gender, eyes, count, db_path=DB_PATH):
    enc_json = json.dumps(encoding.tolist()) if encoding is not None else None
    created_at = datetime.utcnow().isoformat()
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    try:
        cur.execute("""  
        INSERT INTO faces (id, encoding, age, gender, eyes, emotion, count, created_at)  
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)  
        ON CONFLICT(id) DO UPDATE SET  
            encoding=excluded.encoding,  
            age=excluded.age,  
            gender=excluded.gender,  
            eyes=excluded.eyes,  
            count=excluded.count,  
            created_at=excluded.created_at  
        """, (face_id, enc_json, age, gender, eyes, None, count, created_at))
        conn.commit()
    finally:
        conn.close()

# --- ONLY THIS FUNCTION IS CHANGED! ---
def generate_id13():
    while True:
        new_id = str(random.randint(10 ** 12, 10 ** 13 - 1))
        if not new_id.startswith("0"):
            return new_id
# --------------------------------------

def encoding_distance_to_sim(dist):
    sim = max(0.0, (1.0 - dist)) * 100.0
    if sim > 100.0: sim = 100.0
    if sim < 0.0: sim = 0.0
    return sim

def find_best_match(encoding, known_faces):
    """
    Returns:
      face_id, similarity, original_index, age, gender, eyes, count
    or
      None, 0.0, None, None, None, None, None
    """
    if encoding is None or not known_faces:
        return None, 0.0, None, None, None, None, None

    valid_encs = []
    valid_infos = []  # (face_id, age, gender, eyes, count, original_index)

    for idx, face in enumerate(known_faces):
        # known_faces entries expected: (face_id, enc, age, gender, eyes, count)
        try:
            face_id, enc, age, gender, eyes, count = face
        except Exception:
            # fallback if structure differs
            face_id = face[0]
            enc = np.array(face[1])
            age = face[2] if len(face) > 2 else None
            gender = face[3] if len(face) > 3 else None
            eyes = face[4] if len(face) > 4 else None
            count = face[5] if len(face) > 5 else None

        if enc is None:
            continue
        # only compare same-size embeddings
        if hasattr(enc, "shape") and enc.shape == encoding.shape:
            valid_encs.append(enc)
            valid_infos.append((face_id, age, gender, eyes, count, idx))

    if not valid_encs:
        return None, 0.0, None, None, None, None, None

    encs = np.array(valid_encs)
    dists = np.linalg.norm(encs - encoding, axis=1)

    best_filtered_idx = int(np.argmin(dists))
    best_dist = float(dists[best_filtered_idx])
    best_sim = encoding_distance_to_sim(best_dist)

    face_id, age, gender, eyes, count, original_index = valid_infos[best_filtered_idx]

    return face_id, best_sim, original_index, age, gender, eyes, count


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

def get_mediapipe_faces(frame_rgb, face_detector):
    results = face_detector.process(frame_rgb)
    boxes = []
    if results.detections:
        ih, iw = frame_rgb.shape[:2]
        for detection in results.detections:
            bboxC = detection.location_data.relative_bounding_box
            x = int(bboxC.xmin * iw)
            y = int(bboxC.ymin * ih)
            w = int(bboxC.width * iw)
            h = int(bboxC.height * ih)
            x = max(0, x)
            y = max(0, y)
            boxes.append((y, x + w, y + h, x))  # top, right, bottom, left
    return boxes

def get_arcface_embeddings(frame_rgb, found_locations, face_analyzer, min_size=64, pad=0.3):
    """
    Returnează listă de embeddings (sau None) pentru fiecare locație.
    - dacă crop-ul e mic, extindem bounding box cu 'pad' proporțional
    - ne asigurăm că crop-ul are dimensiunea minimă min_size
    """
    encs = []
    ih, iw = frame_rgb.shape[:2]
    for (top, right, bottom, left) in found_locations:
        # extindere proporțională
        h = max(1, bottom - top)
        w = max(1, right - left)
        expand_h = int(h * pad)
        expand_w = int(w * pad)
        top2 = max(0, top - expand_h)
        left2 = max(0, left - expand_w)
        bottom2 = min(ih, bottom + expand_h)
        right2 = min(iw, right + expand_w)

        # forțăm dimensiunea minimă
        h2 = bottom2 - top2
        w2 = right2 - left2
        if h2 < min_size or w2 < min_size:
            # centrăm și extindem
            cy = (top2 + bottom2) // 2
            cx = (left2 + right2) // 2
            half = max(min_size // 2, int(max(h2, w2) // 2) + 1)
            top2 = max(0, cy - half)
            bottom2 = min(ih, cy + half)
            left2 = max(0, cx - half)
            right2 = min(iw, cx + half)

        if bottom2 <= top2 or right2 <= left2:
            encs.append(None)
            continue

        crop = frame_rgb[top2:bottom2, left2:right2]
        if crop.size == 0:
            encs.append(None)
            continue

        crop_bgr = cv2.cvtColor(crop, cv2.COLOR_RGB2BGR)
        try:
            faces = face_analyzer.get(crop_bgr)
        except Exception as e:
            print(f"[ARCFACE ERROR] excepție la get(): {e}")
            faces = None

        if faces and len(faces) > 0 and getattr(faces[0], "normed_embedding", None) is not None:
            emb = np.array(faces[0].normed_embedding)
            encs.append(emb)
        else:
            encs.append(None)
    return encs


def video_loop(camera_index=0):
    known_faces = load_known_faces_from_db()
    recent_confirmations = {}
    print(f"[DB] {len(known_faces)} encodări încărcate din {DB_PATH}")
    write_log(f"[START] Loaded {len(known_faces)} encodings from DB")

    # --- TRACKING / BUFFER (înlocuiește unknown_buffer cu tracks mai robust) ---
    tracks = {}  # key -> { first_seen, last_seen, count, enc, center, box }
    TRACK_MAX_DIST_PIX = 80          # centri mai apropiați decât atât => posibil același track
    TRACK_MIN_SIM = 55.0             # similaritate (%) minimă pentru a lega embeddings la același track
    # ---------------------------------------------------------------------------

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print("Eroare: nu pot accesa camera.")
        return

    cv2.namedWindow("Surveillance", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Surveillance", 800, 600)

    last_alerts = {}
    alert_cooldown = 5.0

    # FPS: păstrăm ultimul fps calculat și îl desenăm pe fiecare frame
    fps_time = time.time()
    frame_count = 0
    last_fps = 0.0
    FPS_UPDATE_INTERVAL = 0.5  # secunde, cât de des recalculăm FPS

    # Initialize mediapipe face detector (full-range pentru distanțe mai mari)
    mp_face = mp.solutions.face_detection
    # model_selection=1 -> mai bine pentru diferite distanțe (mai mic-mare)
    face_detector = mp_face.FaceDetection(model_selection=1, min_detection_confidence=0.35)

    # InsightFace ArcFace model (mărim det_size pentru a fi mai sensibil la fețe mici)
    face_analyzer = FaceAnalysis(name="buffalo_l", providers=['CPUExecutionProvider'])
    face_analyzer.prepare(ctx_id=0, det_size=(320, 320))

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Camera nu mai furnizează frame-uri.")
                break

            # Procesare într-un try/except pentru a prinde erori pe frame
            try:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                ih, iw = frame.shape[:2]
                found_locations = []
                centers = []

                # Scales: folosim SCALES definit sus
                for s in SCALES:
                    if s == 1.0:
                        small = frame_rgb
                        scale_factor = 1.0
                    else:
                        small = cv2.resize(frame_rgb, (int(iw * s), int(ih * s)))
                        scale_factor = 1.0 / s

                    boxes = get_mediapipe_faces(small, face_detector)
                    if not boxes:
                        continue

                    for top, right, bottom, left in boxes:
                        if scale_factor != 1.0:
                            top = int(top * scale_factor)
                            right = int(right * scale_factor)
                            bottom = int(bottom * scale_factor)
                            left = int(left * scale_factor)

                        center = ((left + right) // 2, (top + bottom) // 2)

                        # deduplicate aproape de același centru
                        too_close = False
                        for (ot, or_, ob, ol) in found_locations:
                            ocenter = ((ol + or_) // 2, (ot + ob) // 2)
                            if abs(ocenter[0] - center[0]) < 20 and abs(ocenter[1] - center[1]) < 20:
                                too_close = True
                                break
                        if too_close:
                            continue

                        found_locations.append((top, right, bottom, left))
                        centers.append(center)

                # DEBUG: arătăm ce detectări sunt și desenăm box-urile
                if found_locations:
                    print(f"[DETECT] {len(found_locations)} box(es) found this frame")
                else:
                    print("[DETECT] no faces detected in this frame")

                for (top, right, bottom, left) in found_locations:
                    cv2.rectangle(frame, (left, top), (right, bottom), (0, 0, 255), 2)

                encs = []
                if found_locations:
                    encs = get_arcface_embeddings(frame_rgb, found_locations, face_analyzer)

                # DEBUG: arătăm starea embeddings
                for i, e in enumerate(encs):
                    if e is None:
                        print(f"[EMB] face#{i} -> embedding = None")
                    else:
                        print(f"[EMB] face#{i} -> embedding shape = {e.shape}")

                now = time.time()
                for (loc, enc, center) in zip(found_locations, encs, centers):
                    if enc is None:
                        continue
                    top, right, bottom, left = loc
                    w = right - left
                    # ratio = w / max(1, iw)  # nu folosim momentan

                    # 1) încercare de match cu DB cunoscut
                    match_id, match_sim, match_idx, match_age, match_gender, match_eyes, match_count = find_best_match(enc, known_faces)
                    print(f"[MATCH_CHECK] match_id={match_id} sim={match_sim:.1f}% idx={match_idx}")

                    if match_id is not None:
                        # (comportamentul de update/alert rămâne similar)
                        old_id = match_id
                        old_age = match_age
                        old_gender = match_gender
                        old_eyes = match_eyes
                        old_count = match_count
                        old_enc = known_faces[match_idx][1] if match_idx is not None and match_idx < len(known_faces) else None

                        if match_sim >= LEARN_IMMEDIATE_THRESHOLD:
                            try:
                                if old_enc is not None:
                                    merged = (old_enc * old_count + enc) / (old_count + 1)
                                else:
                                    merged = enc
                            except Exception:
                                merged = enc
                            new_count = (old_count or 0) + 1
                            upsert_face_db(old_id, merged, old_age, old_gender, old_eyes, new_count)
                            # actualizează known_faces local
                            if match_idx is not None and match_idx < len(known_faces):
                                known_faces[match_idx] = (old_id, merged, old_age, old_gender, old_eyes, new_count)
                            line = f"[LEARN_IMMEDIATE] ID {old_id} updated (sim={match_sim:.1f}%)"
                            print(line)
                            write_log(line)

                            if match_sim >= VIDEO_ALERT_THRESHOLD:
                                last = last_alerts.get(old_id, 0)
                                if now - last > alert_cooldown:
                                    last_alerts[old_id] = now
                                    print(f"[ALERT] {time.strftime('%Y-%m-%d %H:%M:%S')} - Detected {match_sim:.1f}% similarity with ID {old_id}")
                                    write_log(f"[ALERT] Detected {match_sim:.1f}% similarity with ID {old_id}")

                        elif LEARN_CAUTIOUS_LOW <= match_sim < LEARN_CAUTIOUS_HIGH:
                            recs = recent_confirmations.get(old_id, [])
                            recs.append((now, match_sim))
                            recs = [(t, s) for (t, s) in recs if now - t <= CAUTIOUS_CONFIRM_WINDOW]
                            recent_confirmations[old_id] = recs

                            if len(recs) >= CAUTIOUS_REQUIRED_COUNT:
                                try:
                                    merged = old_enc * (1.0 - CAUTIOUS_WEIGHT) + enc * CAUTIOUS_WEIGHT if old_enc is not None else enc
                                except Exception:
                                    merged = enc
                                new_count = (old_count or 0) + 1
                                upsert_face_db(old_id, merged, old_age, old_gender, old_eyes, new_count)
                                if match_idx is not None and match_idx < len(known_faces):
                                    known_faces[match_idx] = (old_id, merged, old_age, old_gender, old_eyes, new_count)
                                line = f"[LEARN_CAUTIOUS] ID {old_id} cautious update (sim={match_sim:.1f}%, confirmations={len(recs)})"
                                print(line)
                                write_log(line)
                                if match_sim >= VIDEO_ALERT_THRESHOLD:
                                    last = last_alerts.get(old_id, 0)
                                    if now - last > alert_cooldown:
                                        last_alerts[old_id] = now
                                        print(f"[ALERT] {time.strftime('%Y-%m-%d %H:%M:%S')} - Detected {match_sim:.1f}% similarity with ID {old_id}")
                                        write_log(f"[ALERT] Detected {match_sim:.1f}% similarity with ID {old_id}")
                                recent_confirmations[old_id] = []
                            else:
                                line = f"[POSSIBLE_MATCH] ID {old_id} seen (sim={match_sim:.1f}%, confirmations={len(recs)})"
                                print(line)
                                write_log(line)
                        else:
                            if match_sim >= VIDEO_ALERT_THRESHOLD:
                                last = last_alerts.get(old_id, 0)
                                if now - last > alert_cooldown:
                                    last_alerts[old_id] = now
                                    print(f"[ALERT] {time.strftime('%Y-%m-%d %H:%M:%S')} - Detected {match_sim:.1f}% similarity with ID {old_id}")
                                    write_log(f"[ALERT] Detected {match_sim:.1f}% similarity with ID {old_id}")

                        # IMPORTANT: dacă a fost recunoscut din DB, ștergem orice track temporar ce s-ar suprapune
                        # pentru a evita promovarea la DB dintr-un track deja recunoscut.
                        for tk in list(tracks.keys()):
                            tr = tracks[tk]
                            td = np.hypot(center[0] - tr["center"][0], center[1] - tr["center"][1])
                            if td < TRACK_MAX_DIST_PIX:
                                del tracks[tk]

                    # 2) dacă nu există match în DB suficient de bun => match/actualizare la tracks temporare
                    if match_id is None or match_sim < LEARN_CAUTIOUS_LOW:
                        # găsim cel mai bun track prin combinație centroid + embedding
                        best_key = None
                        best_score = -1.0
                        best_tsim = 0.0
                        for tk, tr in tracks.items():
                            try:
                                td = np.hypot(center[0] - tr["center"][0], center[1] - tr["center"][1])
                            except Exception:
                                td = 9999
                            # similaritate între embeddings (dacă shapes ok)
                            try:
                                d = np.linalg.norm(enc - tr["enc"])
                                tsim = encoding_distance_to_sim(d)
                            except Exception:
                                tsim = 0.0

                            # scor combinat (poți regla ponderea)
                            centroid_score = max(0.0, (TRACK_MAX_DIST_PIX - td) / TRACK_MAX_DIST_PIX)
                            emb_score = tsim / 100.0
                            combined = 0.6 * emb_score + 0.4 * centroid_score
                            if combined > best_score:
                                best_score = combined
                                best_key = tk
                                best_tsim = tsim

                        # dacă găsim un track bun, îl actualizăm
                        if best_key is not None and (best_score > 0.25):
                            tr = tracks[best_key]
                            try:
                                if tr["enc"] is None or tr["enc"].shape != enc.shape:
                                    tr["enc"] = enc
                                else:
                                    tr["enc"] = (tr["enc"] * tr["count"] + enc) / (tr["count"] + 1)
                            except Exception:
                                tr["enc"] = enc
                            tr["center"] = center
                            tr["box"] = loc
                            tr["last_seen"] = now
                            tr["count"] += 1

                            # dacă track-ul a strâns destule confirmări în fereastra de timp => promovăm la DB
                            if tr["count"] >= CAUTIOUS_REQUIRED_COUNT and now - tr["first_seen"] <= CAUTIOUS_CONFIRM_WINDOW:
                                new_id = generate_id13()
                                upsert_face_db(new_id, tr["enc"], None, None, None, 1)
                                known_faces.append((new_id, tr["enc"], None, None, None, 1))
                                line = f"[NEW_FACE] Added ID {new_id} from track (count={tr['count']})"
                                print(line)
                                write_log(line)
                                del tracks[best_key]
                        else:
                            # creare track nou
                            k = str(uuid.uuid4())[:8]
                            tracks[k] = {
                                "first_seen": now,
                                "last_seen": now,
                                "count": 1,
                                "enc": enc,
                                "center": center,
                                "box": loc,
                            }
                            line = f"[TRACK_CREATED] key={k}"
                            print(line)
                            write_log(line)

                # curățăm recent_confirmations expirate
                now_global = time.time()
                for k in list(recent_confirmations.keys()):
                    recs = [(t, s) for (t, s) in recent_confirmations[k] if now_global - t <= CAUTIOUS_CONFIRM_WINDOW]
                    if recs:
                        recent_confirmations[k] = recs
                    else:
                        del recent_confirmations[k]

                # curățăm tracks vechi (dacă nu mai apar în fereastră)
                for k in list(tracks.keys()):
                    if now_global - tracks[k]["last_seen"] > CAUTIOUS_CONFIRM_WINDOW:
                        del tracks[k]

                # FPS update: calculăm la interval și desenăm mereu ultimul fps
                frame_count += 1
                now_f = time.time()
                if now_f - fps_time >= FPS_UPDATE_INTERVAL:
                    last_fps = frame_count / (now_f - fps_time)
                    fps_time = now_f
                    frame_count = 0

                cv2.putText(frame, f"FPS: {last_fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

            except Exception as e:
                print(f"[ERROR] Exception in frame processing: {e}")
                write_log(f"[ERROR] Exception in frame processing: {e}")

            cv2.imshow("Surveillance", frame)
            key = cv2.waitKey(1)
            if key & 0xFF == ord("q"):
                break
            if key & 0xFF == ord("r"):
                known_faces = load_known_faces_from_db()
                print(f"[DB] Reîncărcat DB: {len(known_faces)} encodări")
                write_log(f"[DB] Reloaded {len(known_faces)} encodings")

    finally:
        cap.release()
        cv2.destroyAllWindows()
        try:
            face_detector.close()
        except Exception:
            pass


if __name__ == "__main__":
    video_loop(camera_index=0)
