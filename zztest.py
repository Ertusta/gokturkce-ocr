import cv2
import numpy as np
from matplotlib import pyplot as plt
from tensorflow import keras
import subprocess

# --- Parametreler ---
min_alan_yuzde = 0.01
max_alan_yuzde = 15.0
max_x_yuzde = 25.0
max_y_yuzde = 65.0
max_doluluk_yuzde = 100.0
min_confidence = 0.0
ratio = 15.0
panel_h_offset = 1.2
panel_w_offset = 1.3
kelime_ayirma_katsayisi = 2
birlesme_toleransi = 0.9

MODEL_PATH = 'dokunma.h5'
IMG_SIZE = 64
LIST_FILE_PATH = 'siniflar.txt'
img = cv2.imread('testler/test15.png')

# --- Fonksiyonlar ---
def show(title, image):
        
        win = f"DEBUG: {title}"
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win, 600, 600)
        cv2.imshow(win, image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        

        

import cv2
import numpy as np

import cv2
import numpy as np

def resize_with_padding(img, target_size):
    #show("1. Girdi", img)

    # 1. Gürültü Temizleme (Başa Alındı)
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img.copy()

    thresh_initial = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY_INV)[1]
    contours, _ = cv2.findContours(thresh_initial, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    h_orig, w_orig = gray.shape[:2]
    min_area = (h_orig * w_orig) * 0.01

    for cnt in contours:
        if cv2.contourArea(cnt) < min_area:
            cv2.drawContours(gray, [cnt], -1, 255, -1)
            
    #show("2. Gurultu Temizleme Sonrasi", gray)

    # 2. Erozyon
    kernel = np.ones((2, 2), np.uint8)
    img_eroded = cv2.erode(gray, kernel, iterations=1)
    #show("3. Erozyon Sonrasi", img_eroded)

    # 3. Boyutlandırma
    h, w = img_eroded.shape[:2]
    safe_target = target_size * 0.5
    scale = min(safe_target / h, safe_target / w)
    new_w, new_h = int(w * scale), int(h * scale)

    resized = cv2.resize(img_eroded, (new_w, new_h), interpolation=cv2.INTER_AREA)
    #show("4. Resize Sonrasi", resized)

    # 4. Canvas ve Yerleştirme
    canvas = np.ones((target_size, target_size), dtype=np.uint8) * 255
    y_offset = (target_size - new_h) // 2
    x_offset = (target_size - new_w) // 2
    canvas[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized
    #show("5. Canvas Sonrasi", canvas)

    # 5. Final Çıktı
    _, final_binary = cv2.threshold(canvas, 128, 255, cv2.THRESH_BINARY)
    canvas_rgb = cv2.cvtColor(final_binary, cv2.COLOR_GRAY2RGB)
    #show("6. Final RGB", canvas_rgb)

    return canvas_rgb.astype('float32')
    




def label_to_gokturk_char(class_label):
    unicode_value = int(class_label.replace('U', '0x'), 16)
    return chr(unicode_value)

# --- Hazırlık ---
model = keras.models.load_model(MODEL_PATH)
with open(LIST_FILE_PATH, 'r', encoding='utf-8') as f:
    class_names = [line.strip() for line in f.readlines()]


gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Ters Renk Kontrolü
if np.sum(gray < 128) > np.sum(gray >= 128):
    gray = 255 - gray

gray[gray >= 128] = 255
gray[gray < 128] = 0

gray_inv = 255 - gray
contours, _ = cv2.findContours(gray_inv, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

img_height, img_width = gray.shape
max_x = (max_x_yuzde / 100) * img_width
max_y = (max_y_yuzde / 100) * img_height

yeni_resim = np.ones_like(gray) * 255
kontur_listesi = []

#show("Kontur Sonrasix", gray)

for contour in contours:
    x, y, w, h = cv2.boundingRect(contour)
    roi = gray[y:y+h, x:x+w]
    black_pixels = np.sum(roi == 0)
    percentage = (black_pixels / (img_width * img_height)) * 100
    aspect_ratio = max(w, h) / max(min(w, h), 1)
    
    if aspect_ratio <= ratio and min_alan_yuzde <= percentage <= max_alan_yuzde and w <= max_x and h <= max_y:
        if (black_pixels / (w * h)) * 100 <= max_doluluk_yuzde:
            yeni_resim[y:y+h, x:x+w] = roi
            kontur_listesi.append((x, y, w, h, roi))

#show("Kontur Sonrasi", yeni_resim)

satirlar = []
konturler_kopyasi = sorted(kontur_listesi, key=lambda k: k[1] + k[3]//2)
max_h = max([h for x, y, w, h, roi in kontur_listesi]) if kontur_listesi else 1

while konturler_kopyasi:
    ilk = konturler_kopyasi.pop(0)
    ilk_y = ilk[1] + ilk[3]//2
    satir = [ilk]
    kalan = []
    for k in konturler_kopyasi:
        if abs((k[1] + k[3]//2) - ilk_y) < max_h * 0.6:
            satir.append(k)
        else:
            kalan.append(k)
    konturler_kopyasi = kalan
    satirlar.append(sorted(satir, key=lambda k: k[0]))

# Analiz Parametreleri
ortalama_yukseklik = int(np.mean([h for x, y, w, h, roi in kontur_listesi]))
panel_width = int(np.mean([w for x, y, w, h, roi in kontur_listesi]) * panel_w_offset)
panel_height = int(max_h * panel_h_offset)

# --- İşleme Döngüsü ---
panel_gorseli = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
detected_chars_list = []
panel_idx = 0

for satir_no, satir_konturleri in enumerate(satirlar):
    if not satir_konturleri: continue
    
    # Kelime Eşiği
    x_dist = [satir_konturleri[i+1][0] - (satir_konturleri[i][0] + satir_konturleri[i][2]) 
              for i in range(len(satir_konturleri)-1) if (satir_konturleri[i+1][0] - (satir_konturleri[i][0] + satir_konturleri[i][2])) > 0]
    kelime_esik = np.mean(x_dist) * kelime_ayirma_katsayisi if x_dist else panel_width * kelime_ayirma_katsayisi
    
    current_panel_x = satir_konturleri[0][0]
    current_panel_y = int((satir_konturleri[0][1] + satir_konturleri[0][3]//2) - panel_height // 2)
    kontur_index = 0
    
    # SAĞ SINIR DÜZELTMESİ: Sadece kontür bitene kadar dön
    while kontur_index < len(satir_konturleri):
        p_x, p_y = current_panel_x, current_panel_y
        
        # Panelin sağ tarafı resmi taşarsa genişliği kırp
        act_p_w = panel_width
        if p_x + act_p_w > img_width:
            act_p_w = img_width - p_x
            
        if p_x < 0 or p_y < 0 or p_y + panel_height > img_height or act_p_w <= 0:
            break

        # Panel içindeki kontürleri topla
        panel_konturler = []
        kucuk_var = False
        tum_icindekiler = []
        
        for i, k in enumerate(satir_konturleri[kontur_index:]):
            cx, cy = k[0] + k[2]//2, k[1] + k[3]//2
            # act_p_w yerine orijinal panel_width ile kontrol edebiliriz ya da act_p_w
            if p_x <= cx < p_x + act_p_w and p_y <= cy < p_y + panel_height:
                tum_icindekiler.append(k)
                if k[3] <= ortalama_yukseklik * birlesme_toleransi:
                    kucuk_var = True
        
        if kucuk_var:
            panel_konturler = tum_icindekiler
        elif tum_icindekiler:
            panel_konturler = [tum_icindekiler[0]]
            
        # Görselleştirme (Mavi Paneller)
        cv2.rectangle(panel_gorseli, (int(p_x), int(p_y)), (int(p_x + act_p_w), int(p_y + panel_height)), (255, 0, 0), 1)

        if not panel_konturler:
            if kontur_index < len(satir_konturleri):
                current_panel_x = satir_konturleri[kontur_index][0]
            else:
                current_panel_x += panel_width
            panel_idx += 1
            continue
        
        # Birleşik ROI ve Tahmin
        mx = min([k[0] for k in panel_konturler])
        my = min([k[1] for k in panel_konturler])
        maxw = max([k[0]+k[2] for k in panel_konturler])
        maxh = max([k[1]+k[3] for k in panel_konturler])
        
        combined_roi = yeni_resim[my:maxh, mx:maxw]
        model_in = resize_with_padding(combined_roi, IMG_SIZE)
        preds = model.predict(np.expand_dims(model_in, 0), verbose=0)[0]
        
        idx = np.argmax(preds)
        if preds[idx] >= min_confidence:
            char = label_to_gokturk_char(class_names[idx])
            detected_chars_list.append(char)
            cv2.rectangle(panel_gorseli, (mx, my), (maxw, maxh), (0, 255, 0), 2)
            cv2.putText(panel_gorseli, f"{class_names[idx]}", (mx, my-5), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 0), 1)

        # Kelime Ayrımı Kontrolü
        last_idx = kontur_index + len(panel_konturler) - 1
        if last_idx + 1 < len(satir_konturleri):
            dist = satir_konturleri[last_idx+1][0] - (satir_konturleri[last_idx][0] + satir_konturleri[last_idx][2])
            if dist >= kelime_esik:
                detected_chars_list.append(':')
                cv2.line(panel_gorseli, (int(satir_konturleri[last_idx][0] + satir_konturleri[last_idx][2]), p_y), 
                         (int(satir_konturleri[last_idx][0] + satir_konturleri[last_idx][2]), p_y + panel_height), (0, 0, 255), 2)

        kontur_index += len(panel_konturler)
        if kontur_index < len(satir_konturleri):
            current_panel_x = satir_konturleri[kontur_index][0]
        else:
            current_panel_x += panel_width
        panel_idx += 1

    if satir_no < len(satirlar) - 1:
        detected_chars_list.append('\n')

# Sonuçlar
final_text = "".join(detected_chars_list)
print(f"\n>>> Tespit Edilen Metin:\n{final_text}")

with open('result.txt', 'w', encoding='utf-8') as f:
    f.write(final_text)

subprocess.run(['python', 'post.py'])

plt.figure(figsize=(15, 10))
plt.imshow(panel_gorseli)
plt.axis('off')
plt.show()