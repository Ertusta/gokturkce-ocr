import cv2
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import pathlib
import os

# --- 1. AYARLAR ---
MODEL_PATH = 'en_iyi_gokturkce_model.h5'
IMG_PATH = 'testler/test4.png'  
DATA_DIR = "ozel"               
LIST_FILE_PATH = 'siniflar.txt' 
IMG_SIZE = 64                   

# --- KÜÇÜK KUTULARI ENGELLEME AYARLARI ---
MIN_WIDTH = 10    
MIN_HEIGHT = 11   
MIN_AREA = 170    

# --- YENİ: GÜRÜLTÜYÜ TEMİZLEME AYARLARI ---
NOISE_KERNEL_SIZE = 3  # Gürültü temizleme için kernel boyutu
BLUR_KERNEL = 3        # Blur kernel (tek sayı olmalı)
MIN_CONTOUR_SOLIDITY = 0.3  # Minimum doluluk oranı (gürültüyü filtrele)

# --- FONKSİYON: ETİKETİ HARFE ÇEVİRME ---
def label_to_gokturk_char(label):
    if label.startswith('U'):
        try:
            hex_code = label.replace('U', '')
            return chr(int(hex_code, 16))
        except ValueError:
            return label
    return label

# --- 2. RESİZE FONKSİYONU ---
def resize_with_padding(img, target_size=64):
    h, w = img.shape[:2]
    scale = target_size / max(h, w)
    new_w = int(w * scale)
    new_h = int(h * scale)
    
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    canvas = np.full((target_size, target_size, 3), 255, dtype=np.uint8)
    
    x_offset = (target_size - new_w) // 2
    y_offset = (target_size - new_h) // 2
    
    if len(resized.shape) == 2:
        canvas[y_offset:y_offset+new_h, x_offset:x_offset+new_w, 0] = resized
        canvas[y_offset:y_offset+new_h, x_offset:x_offset+new_w, 1] = resized
        canvas[y_offset:y_offset+new_h, x_offset:x_offset+new_w, 2] = resized
    else:
        canvas[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized
    return canvas

# --- 3. SINIF LİSTESİ ---
def get_class_names():
    if os.path.exists(LIST_FILE_PATH):
        try:
            with open(LIST_FILE_PATH, 'r', encoding='utf-8') as f:
                return [line.strip() for line in f if line.strip()]
        except:
            pass

    if os.path.exists(DATA_DIR):
        data_path = pathlib.Path(DATA_DIR)
        return sorted([item.name for item in data_path.glob('*') 
                       if item.is_dir() and not item.name.startswith('.')])
    return None

# --- YENİ: KONTÜR KALİTE KONTROLÜ ---
def is_valid_contour(contour, w, h, area):
    """Konturun gerçek bir harf olup olmadığını kontrol et"""
    # Temel boyut kontrolü
    if w < MIN_WIDTH or h < MIN_HEIGHT or area < MIN_AREA:
        return False
    
    # En-boy oranı kontrolü
    aspect_ratio = w / float(h)
    if aspect_ratio > 6 or aspect_ratio < 0.15:
        return False
    
    # Doluluk oranı (solidity) - gürültü genelde düzensiz olur
    hull = cv2.convexHull(contour)
    hull_area = cv2.contourArea(hull)
    if hull_area > 0:
        solidity = area / hull_area
        if solidity < MIN_CONTOUR_SOLIDITY:
            return False
    
    return True

# --- 4. GELİŞTİRİLMİŞ TEST FONKSİYONU ---
def run_test(image_path):
    class_names = get_class_names()
    if not class_names: return

    if not os.path.exists(MODEL_PATH):
        print("❌ HATA: Model dosyası bulunamadı!")
        return

    print("⏳ İşleniyor...")
    model = tf.keras.models.load_model(MODEL_PATH)

    original_img = cv2.imread(image_path)
    if original_img is None:
        print(f"❌ HATA: Resim okunamadı -> {image_path}")
        return

    # --- GELİŞTİRİLMİŞ GÖRÜNTÜ İŞLEME ---
    gray = cv2.cvtColor(original_img, cv2.COLOR_BGR2GRAY)
    
    # 1. Hafif blur ile gürültüyü azalt
    gray = cv2.GaussianBlur(gray, (BLUR_KERNEL, BLUR_KERNEL), 0)
    
    # 2. CLAHE ile kontrast artırma (siyah harfleri belirginleştir)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8,8))
    gray = clahe.apply(gray)
    
    # 3. Otsu threshold ile siyah-beyaz ayırma (daha iyi)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    # 4. Morphological operations - gürültüyü temizle
    # Önce küçük gürültüleri temizle (opening)
    kernel_small = np.ones((NOISE_KERNEL_SIZE, NOISE_KERNEL_SIZE), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel_small, iterations=1)
    
    # Sonra harfleri biraz güçlendir (closing)
    kernel_medium = np.ones((2, 2), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel_medium, iterations=1)
    
    # Hafif dilate ile harfleri belirginleştir
    thresh = cv2.dilate(thresh, kernel_medium, iterations=1)

    # Debug için threshold görüntüsünü göster (isteğe bağlı)
    # cv2.imshow('Threshold', thresh)
    # cv2.waitKey(0)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Konturları filtrele ve sırala
    valid_contours = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        area = cv2.contourArea(c)
        if is_valid_contour(c, w, h, area):
            valid_contours.append((c, (x, y, w, h)))
    
    if not valid_contours:
        print("⚠️ Hiçbir harf bulunamadı.")
        return
    
    # Soldan sağa sırala
    valid_contours = sorted(valid_contours, key=lambda item: item[1][0])

    output_img = original_img.copy()
    detected_chars_list = []

    for contour, rect in valid_contours:
        x, y, w, h = rect
        
        # Harfi Kes
        roi = gray[y:y+h, x:x+w]
        
        # Otsu threshold ile temizle
        _, roi_binary = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Küçük gürültüleri temizle
        roi_binary = cv2.morphologyEx(roi_binary, cv2.MORPH_OPEN, 
                                       np.ones((2,2), np.uint8), iterations=1)

        # Modele Ver
        model_input_img = resize_with_padding(roi_binary, target_size=IMG_SIZE)
        img_array = np.expand_dims(model_input_img, axis=0)
        
        predictions = model.predict(img_array, verbose=0)[0]
        predicted_idx = np.argmax(predictions)
        confidence = predictions[predicted_idx]
        
        # Düşük güvenilirlikli tahminleri atla (isteğe bağlı)
        if confidence < 0.3:  # %30'dan düşük güven -> muhtemelen gürültü
            continue
        
        # Sınıf Adını Al ve Dönüştür
        class_label = class_names[predicted_idx]
        real_char = label_to_gokturk_char(class_label)
        detected_chars_list.append(real_char)

        # Resme Çizim
        color = (0, 255, 0) if confidence > 0.7 else (0, 165, 255)  # Yüksek güven = yeşil, düşük = turuncu
        cv2.rectangle(output_img, (x, y), (x+w, y+h), color, 2)
        
        # Güven skorunu da göster
        label_text = f"{class_label} ({confidence:.2f})"
        cv2.putText(output_img, label_text, (x, y-5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1)

    # --- KONSOLA SONUCU BAS ---
    final_text = "".join(detected_chars_list)
    
    print("\n" + "="*40)
    print("📜 GÖKTÜRKÇE OKUMA SONUCU:")
    print("-" * 40)
    print(final_text)
    print("-" * 40)
    print(f"Toplam {len(detected_chars_list)} harf bulundu")
    print("="*40 + "\n")

    # Görseli Göster
    plt.figure(figsize=(12, 7))
    plt.imshow(cv2.cvtColor(output_img, cv2.COLOR_BGR2RGB))
    plt.title(f"Bulunan Harf Sayisi: {len(detected_chars_list)}")
    plt.axis('off')
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    run_test(IMG_PATH)