import os, cv2, numpy as np, pickle

data_dir = os.path.join("data", "dataset")
people, images, labels = [], [], []

# kumpulkan data
for person in sorted(os.listdir(data_dir)):
    pdir = os.path.join(data_dir, person)
    if not os.path.isdir(pdir): continue
    pid = len(people)
    people.append(person)
    for fn in os.listdir(pdir):
        if not fn.lower().endswith((".jpg",".png",".jpeg")): continue
        img = cv2.imread(os.path.join(pdir, fn), cv2.IMREAD_GRAYSCALE)
        if img is None: continue
        img = cv2.resize(img, (200,200))
        images.append(img)
        labels.append(pid)

images = np.array(images, dtype=np.uint8)
labels = np.array(labels, dtype=np.int32)

print(f"[INFO] total images: {len(images)} | classes: {people}")

# buat & latih LBPH
recognizer = cv2.face.LBPHFaceRecognizer_create(
    radius=1, neighbors=8, grid_x=8, grid_y=8
)
recognizer.train(images, labels)

os.makedirs("models", exist_ok=True)
recognizer.write("models/lbph_face.yml")
with open("models/labels.pkl","wb") as f:
    pickle.dump(people, f)

print("[OK] Model tersimpan: models/lbph_face.yml")
print("[OK] Label map: models/labels.pkl ->", people)
