import cv2
import numpy as np
from matplotlib import pyplot as plt
from tensorflow import keras

min_alan_yuzde = 0.1
max_alan_yuzde = 15.0
max_x_yuzde = 25.0
max_y_yuzde = 65.0
max_doluluk_yuzde = 100.0
min_confidence = 0.0
ratio=10.0
SATIR_SAYISI = 12

MODEL_PATH = '64.h5'
IMG_SIZE = 64
LIST_FILE_PATH = 'siniflar.txt'
img = cv2.imread('testler/test12.png')

def resize_with_padding(img, target_size):
    h, w = img.shape
    safe_target = target_size * 0.9
    scale = min(safe_target / h, safe_target / w)
    new_w = int(w * scale)
    new_h = int(h * scale)
    
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    
    canvas = np.ones((target_size, target_size), dtype=np.uint8) * 255
    y_offset = (target_size - new_h) // 2
    x_offset = (target_size - new_w) // 2
    canvas[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized

    canvas_rgb = cv2.cvtColor(canvas, cv2.COLOR_GRAY2RGB)
    return canvas_rgb.astype('float32')

def label_to_gokturk_char(class_label):
    unicode_value = int(class_label.replace('U', '0x'), 16)
    return chr(unicode_value)

model = keras.models.load_model(MODEL_PATH)

with open(LIST_FILE_PATH, 'r', encoding='utf-8') as f:
    class_names = [line.strip() for line in f.readlines()]


gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

koyu_piksel = np.sum(gray < 128)
acik_piksel = np.sum(gray >= 128)

print(f"128'den koyu piksel sayısı: {koyu_piksel}")
print(f"128'den açık piksel sayısı: {acik_piksel}")

if koyu_piksel > acik_piksel:
    gray = 255 - gray
    print("Resim ters çevrildi")

gray[gray >= 128] = 255
gray[gray < 128] = 0

gray_inv = 255 - gray
contours, _ = cv2.findContours(gray_inv, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

total_area = gray.shape[0] * gray.shape[1]
yeni_resim = np.ones_like(gray) * 255

img_width = gray.shape[1]
img_height = gray.shape[0]
max_x = (max_x_yuzde / 100) * img_width
max_y = (max_y_yuzde / 100) * img_height

kontur_listesi = []

for contour in contours:
    x, y, w, h = cv2.boundingRect(contour)
    area = w * h
    percentage = (area / total_area) * 100

    aspect_ratio = max(w, h) / max(min(w, h), 1)
    if aspect_ratio > ratio:  
        continue
    
    if min_alan_yuzde <= percentage <= max_alan_yuzde and w <= max_x and h <= max_y:
        roi = gray[y:y+h, x:x+w]
        siyah_piksel = np.sum(roi == 0)
        doluluk = (siyah_piksel / area) * 100
        
        if doluluk <= max_doluluk_yuzde:
            yeni_resim[y:y+h, x:x+w] = gray[y:y+h, x:x+w]
            kontur_listesi.append((x, y, w, h, roi))
            print(f"Kontür boyutu: {w}x{h}, Alan: {area} piksel, Yüzde: {percentage:.2f}%, Doluluk: {doluluk:.2f}%")

yeni_resim_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
detected_chars_list = []
plt.imshow(yeni_resim, cmap='gray')
plt.axis('off')
plt.show()




satir_yuksekligi = img_height / SATIR_SAYISI

satirlara_ayrilmis = [[] for _ in range(SATIR_SAYISI)]

for kontur in kontur_listesi:
    x, y, w, h, roi = kontur
    merkez_y = y + h / 2
    satir_no = int(merkez_y / satir_yuksekligi)
    
    if satir_no >= SATIR_SAYISI:
        satir_no = SATIR_SAYISI - 1
    satirlara_ayrilmis[satir_no].append(kontur)


kontur_listesi_sorted = []
for satir in satirlara_ayrilmis:
    satir_sorted = sorted(satir, key=lambda k: k[0]) 
    kontur_listesi_sorted.extend(satir_sorted)

for x, y, w, h, roi in kontur_listesi_sorted:
    
    roi = yeni_resim[y:y+h, x:x+w] 



    model_input_img = resize_with_padding(roi, target_size=IMG_SIZE)

    #plt.imshow(model_input_img, cmap='gray')
    #plt.axis('off')
    #plt.show()
    
    
    img_array = np.expand_dims(model_input_img, axis=0)
    
    predictions = model.predict(img_array, verbose=0)[0]
    predicted_idx = np.argmax(predictions)
    confidence = predictions[predicted_idx]
    
    if confidence < min_confidence:
        continue
    
    class_label = class_names[predicted_idx]
    real_char = label_to_gokturk_char(class_label)
    detected_chars_list.append(real_char)
    
    color = (0, 255, 0) 
    cv2.rectangle(yeni_resim_rgb, (x, y), (x + w, y + h), color, 2)
    
    label_text = f"{class_label} ({confidence:.2f})"
    cv2.putText(yeni_resim_rgb, label_text, (x, y-5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1)

final_text = "".join(detected_chars_list)
print(f"\n>>> Tespit Edilen Metin: {final_text}")

plt.imshow(yeni_resim_rgb)
plt.axis('off')
plt.show()