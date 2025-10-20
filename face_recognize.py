import cv2, pickle, time, os

# load model & label
recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read("models/lbph_face.yml")
people = pickle.load(open("models/labels.pkl","rb"))

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Kamera tidak bisa dibuka")

cascade = cv2.CascadeClassifier(cv2.data.haarcascades +
                                "haarcascade_frontalface_default.xml")

# threshold makin kecil makin ketat (umum 40–80; tune sesuai dataset)
THRESH = 65  

while True:
    ok, frame = cap.read()
    if not ok: break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = cascade.detectMultiScale(gray, 1.1, 6, minSize=(80,80))

    for (x,y,w,h) in faces:
        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face, (200,200))

        label_id, conf = recognizer.predict(face)  # conf = jarak (lebih kecil = lebih mirip)
        if conf <= THRESH:
            name = people[label_id]
            color = (0,255,0)
            text = f"{name} ({conf:.1f})"
        else:
            color = (0,0,255)
            text = f"Unknown ({conf:.1f})"

        cv2.rectangle(frame,(x,y),(x+w,y+h),color,2)
        cv2.putText(frame, text, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    cv2.imshow("LBPH Face Recognition", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release(); cv2.destroyAllWindows()
