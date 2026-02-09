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
ratio = 15.0
panel_h_offset = 1.2
panel_w_offset = 1.3

MODEL_PATH = '64.h5'
IMG_SIZE = 64
LIST_FILE_PATH = 'siniflar.txt'
img = cv2.imread('testler/test9.png')

def resize_with_padding(img, target_size):
    h, w = img.shape
    safe_target = target_size * 0.7
    scale = min(safe_target / h, safe_target / w)
    new_w = int(w * scale)
    new_h = int(h * scale)
    
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
    
    canvas = np.ones((target_size, target_size), dtype=np.uint8) * 255
    y_offset = (target_size - new_h) // 2
    x_offset = (target_size - new_w) // 2
    canvas[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized
    
    canvas_rgb = cv2.cvtColor(canvas, cv2.COLOR_GRAY2RGB)
    
    '''
    plt.imshow(canvas_rgb, cmap='gray')
    plt.axis('off')
    plt.show()
    '''
    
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

plt.imshow(yeni_resim, cmap='gray')
plt.axis('off')
plt.show()

# Konturler arası ortalama x uzaklığını hesapla (bu panel genişliği olacak)
satirlar = []
konturler_kopyasi = kontur_listesi.copy()
konturler_kopyasi.sort(key=lambda k: k[1] + k[3]//2)

max_h = max([h for x, y, w, h, roi in kontur_listesi])

print(f"\n>>> Satırlara Ayırma Başlıyor (Tolerans: {max_h * 0.6} piksel)")

while konturler_kopyasi:
    ilk_kontur = konturler_kopyasi.pop(0)
    ilk_merkez_y = ilk_kontur[1] + ilk_kontur[3]//2
    
    satir_konturleri = [ilk_kontur]
    
    kalan = []
    for kontur in konturler_kopyasi:
        kontur_merkez_y = kontur[1] + kontur[3]//2
        y_farki = abs(kontur_merkez_y - ilk_merkez_y)
        
        if y_farki < max_h * 0.6:
            satir_konturleri.append(kontur)
        else:
            kalan.append(kontur)
    
    konturler_kopyasi = kalan
    
    satir_konturleri.sort(key=lambda k: k[0])
    satirlar.append(satir_konturleri)

for i, satir in enumerate(satirlar):
    print(f"Satır {i}: {len(satir)} kontür")

# Ortalama kontür genişliğini hesapla
ortalama_kontuur_genisligi = int(np.mean([w for x, y, w, h, roi in kontur_listesi]))

# Panel boyutları
panel_width = int(ortalama_kontuur_genisligi * panel_w_offset)
panel_height = int(max_h * panel_h_offset)

print(f"\n>>> Ortalama Kontür Genişliği: {ortalama_kontuur_genisligi}")
print(f">>> En Büyük Kontür Yüksekliği: {max_h}")
print(f">>> Panel Boyutu: {panel_width}x{panel_height}")

yeni_resim_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
panel_gorseli = yeni_resim_rgb.copy()

detected_chars_list = []
panel_idx = 0

for satir_no, satir_konturleri in enumerate(satirlar):
    if len(satir_konturleri) == 0:
        continue
    
    ilk_kontur = satir_konturleri[0]
    first_x, first_y, first_w, first_h, _ = ilk_kontur
    first_center_y = first_y + first_h // 2
    
    print(f"\n>>> Satır {satir_no} - İlk Kontür Başlangıcı: ({first_x}, {first_y})")
    
    # Panel başlangıç noktasını kontürün sol kenarına hizala
    current_panel_x = first_x
    current_panel_y = int(first_center_y - panel_height // 2)
    
    kontur_index = 0
    
    while kontur_index < len(satir_konturleri) and current_panel_x + panel_width <= img_width:
        panel_x = current_panel_x
        panel_y = current_panel_y
        
        if panel_x < 0 or panel_y < 0 or panel_y + panel_height > img_height:
            break
        
        panel_center_x = int(panel_x + panel_width // 2)
        panel_center_y = int(panel_y + panel_height // 2)
        
        panel_konturler = []
        
        for kontur in satir_konturleri[kontur_index:]:
            x, y, w, h, roi = kontur
            kontur_center_x = x + w // 2
            kontur_center_y = y + h // 2
            
            if (panel_x <= kontur_center_x < panel_x + panel_width and 
                panel_y <= kontur_center_y < panel_y + panel_height):
                panel_konturler.append(kontur)
        
        cv2.rectangle(panel_gorseli, 
                      (int(panel_x), int(panel_y)), 
                      (int(panel_x + panel_width), int(panel_y + panel_height)), 
                      (255, 0, 0), 1)
        
        cv2.putText(panel_gorseli, f"P{panel_idx}", 
                    (int(panel_x + 5), int(panel_y + 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 0), 1)
        
        if len(panel_konturler) == 0:
            # Boş panel - bir sonraki kontürden devam et
            if kontur_index < len(satir_konturleri):
                next_kontur = satir_konturleri[kontur_index]
                next_x, next_y, next_w, next_h, _ = next_kontur
                current_panel_x = next_x
            else:
                current_panel_x += panel_width
            
            panel_idx += 1
            continue
        
        min_x = min([x for x, y, w, h, roi in panel_konturler])
        min_y = min([y for x, y, w, h, roi in panel_konturler])
        max_x = max([x + w for x, y, w, h, roi in panel_konturler])
        max_y = max([y + h for x, y, w, h, roi in panel_konturler])
        
        combined_w = max_x - min_x
        combined_h = max_y - min_y
        
        combined_roi = yeni_resim[min_y:max_y, min_x:max_x]
        
        '''
        plt.imshow(combined_roi, cmap='gray')
        plt.axis('off')
        plt.show()
        '''
        
        model_input_img = resize_with_padding(combined_roi, target_size=IMG_SIZE)
        
        '''
        plt.imshow(model_input_img / 255.0)
        plt.axis('off')
        plt.show()
        '''
        
        img_array = np.expand_dims(model_input_img, axis=0)
        
        predictions = model.predict(img_array, verbose=0)[0]
        predicted_idx = np.argmax(predictions)
        confidence = predictions[predicted_idx]
        
        if confidence < min_confidence:
            panel_idx += 1
            kontur_index += len(panel_konturler)
            # Bir sonraki kontürden devam et
            if kontur_index < len(satir_konturleri):
                next_kontur = satir_konturleri[kontur_index]
                next_x, next_y, next_w, next_h, _ = next_kontur
                current_panel_x = next_x
            else:
                current_panel_x += panel_width
            continue
        
        class_label = class_names[predicted_idx]
        real_char = label_to_gokturk_char(class_label)
        detected_chars_list.append(real_char)
        
        color = (0, 255, 0)
        cv2.rectangle(panel_gorseli, (min_x, min_y), (max_x, max_y), color, 2)
        
        label_text = f"{class_label} ({confidence:.2f})"
        cv2.putText(panel_gorseli, label_text, (min_x, min_y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1)
        
        kontur_index += len(panel_konturler)
        # Bir sonraki kontürden devam et (paneller kesişmesin)
        if kontur_index < len(satir_konturleri):
            next_kontur = satir_konturleri[kontur_index]
            next_x, next_y, next_w, next_h, _ = next_kontur
            current_panel_x = next_x
        else:
            current_panel_x += panel_width
        panel_idx += 1

final_text = "".join(detected_chars_list)
print(f"\n>>> Tespit Edilen Metin: {final_text}")

plt.figure(figsize=(15, 10))
plt.imshow(panel_gorseli)
plt.title("Panel Grid ve Tespit Edilen Karakterler")
plt.axis('off')
plt.show()