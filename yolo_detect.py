from ultralytics import YOLO
import cv2, time

model = YOLO("yolov8s.pt")  # ganti 'yolov8s.pt' kalau CPU kamu kuat
cap = cv2.VideoCapture(0)
if not cap.isOpened(): raise RuntimeError("Kamera gagal dibuka")

# optional: set resolusi rendah untuk FPS lebih tinggi
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# filter kelas (mis. hanya 'person' = kelas 0 di COCO)
ONLY_PERSON = True

while True:
    ok, frame = cap.read()
    if not ok: break

    # inferensi; ukuran input 640 default. Bisa diturunkan ke 480 utk CPU
    results = model.predict(source=frame, imgsz=640, conf=0.5, verbose=False)

    # ambil frame beranotasi (hasil digambar oleh ultralytics)
    annotated = results[0].plot()

    # kalau mau hitung orang saja
    if ONLY_PERSON:
        count_person = 0
        for b in results[0].boxes:
            cls_id = int(b.cls[0].item())
            if cls_id == 0:  # 0=person (COCO)
                count_person += 1
        cv2.putText(annotated, f"Person: {count_person}", (10,30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,255), 2)

    cv2.imshow("YOLO Detection", annotated)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release(); cv2.destroyAllWindows()
