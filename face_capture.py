import cv2, os, time, sys

PERSON = sys.argv[1] if len(sys.argv) > 1 else "person1"
save_dir = os.path.join("data", "dataset", PERSON)
os.makedirs(save_dir, exist_ok=True)

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Kamera tidak bisa dibuka")

cascade = cv2.CascadeClassifier(cv2.data.haarcascades +
                                "haarcascade_frontalface_default.xml")
if cascade.empty():
    raise RuntimeError("Gagal load Haar Cascade")

count, target = 0, 80   # kumpulkan misal 80 foto
print(f"[INFO] Arahkan wajah ke kamera. Menyimpan ke: {save_dir}")

while True:
    ok, frame = cap.read()
    if not ok: break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = cascade.detectMultiScale(gray, 1.1, 6, minSize=(80,80))
    for (x,y,w,h) in faces:
        cv2.rectangle(frame,(x,y),(x+w,y+h),(0,255,0),2)
        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face, (200, 200))
        fname = os.path.join(save_dir, f"{PERSON}_{count:03d}.jpg")
        cv2.imwrite(fname, face)
        count += 1
        time.sleep(0.03)  # jeda kecil biar variasi
        if count >= target:
            print("[INFO] Pengambilan selesai.")
            cap.release(); cv2.destroyAllWindows()
            sys.exit(0)

    cv2.putText(frame, f"{PERSON} | {count}/{target}", (10,30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
    cv2.imshow("Capture Dataset", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release(); cv2.destroyAllWindows()
