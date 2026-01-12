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

# --- YENİ FONKSİYON: ETİKETİ HARFE ÇEVİRME ---
def label_to_gokturk_char(label):
    """
    Örnek: 'U10C3D' metnini alır -> '𐰽' karakterine çevirir.
    Eğer çeviremezse olduğu gibi geri döndürür.
    """
    if label.startswith('U'):
        try:
            # 'U' harfini at, kalanı 16'lık tabandan sayıya çevir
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

# --- 4. ANA TEST FONKSİYONU ---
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

    gray = cv2.cvtColor(original_img, cv2.COLOR_BGR2GRAY)
    
    # Görüntü İşleme
    thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                   cv2.THRESH_BINARY_INV, 11, 2)
    kernel = np.ones((2,2), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=1) 
    thresh = cv2.dilate(thresh, kernel, iterations=1)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    boundingBoxes = [cv2.boundingRect(c) for c in contours]
    if not boundingBoxes: 
        print("⚠️ Hiçbir harf bulunamadı.")
        return
        
    (contours, boundingBoxes) = zip(*sorted(zip(contours, boundingBoxes), key=lambda b:b[1][0]))

    output_img = original_img.copy()
    
    # SONUÇ METNİ LİSTESİ
    detected_chars_list = []

    for rect in boundingBoxes:
        x, y, w, h = rect
        
        # Filtreleme
        area = w * h
        if w < MIN_WIDTH or h < MIN_HEIGHT or area < MIN_AREA:
            continue
        aspect_ratio = w / float(h)
        if aspect_ratio > 6 or aspect_ratio < 0.15: 
             continue
        
        # Harfi Kes
        roi = gray[y:y+h, x:x+w]
        if np.mean(roi) < 127: roi = 255 - roi 
        _, roi_binary = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # Modele Ver
        model_input_img = resize_with_padding(roi_binary, target_size=IMG_SIZE)
        img_array = np.expand_dims(model_input_img, axis=0)
        
        predictions = model.predict(img_array, verbose=0)[0]
        predicted_idx = np.argmax(predictions)
        
        # Sınıf Adını Al (Örn: U10C3D)
        class_label = class_names[predicted_idx]
        
        # --- DÖNÜŞÜM BURADA YAPILIYOR ---
        # Sınıf adını (U10C3D) gerçek harfe (𐰽) çevir
        real_char = label_to_gokturk_char(class_label)
        
        # Listeye ekle
        detected_chars_list.append(real_char)

        # Resme Çizim
        # NOT: OpenCV resim üzerinde Göktürk harflerini gösteremeyebilir (kutu/? çıkar).
        # Bu yüzden resim üzerine etiketi (U10C..) yazdırıyoruz, konsola harfi yazdıracağız.
        color = (0, 255, 0)
        cv2.rectangle(output_img, (x, y), (x+w, y+h), color, 2)
        cv2.putText(output_img, class_label, (x, y-5), # Resimde kod kalsın (garanti olsun)
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

    # --- KONSOLA GERÇEK METNİ BAS ---
    final_text = "".join(detected_chars_list)
    
    print("\n" + "="*40)
    print("📜 GÖKTÜRKÇE OKUMA SONUCU:")
    print("-" * 40)
    print(final_text)
    print("-" * 40)
    print("="*40 + "\n")

    # Görseli Göster
    plt.figure(figsize=(10, 6))
    plt.imshow(cv2.cvtColor(output_img, cv2.COLOR_BGR2RGB))
    plt.title(f"Bulunan Harf Sayisi: {len(detected_chars_list)}")
    plt.axis('off')
    plt.show()

if __name__ == "__main__":
    run_test(IMG_PATH)