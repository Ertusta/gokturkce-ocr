import os
import cv2
import numpy as np
import random
from tensorflow.keras.preprocessing.image import ImageDataGenerator, img_to_array, load_img

# --- AYARLAR ---
input_folder = "ozel"
output_folder = "augment"
aug_count = 10               # GÜNCELLENDİ: Sayı 2 katına çıktı (Her resimden 10 tane)
BACKGROUND_COLOR = 255 

def add_perspective(img):
    # (Bu fonksiyon aynı kalabilir, gayet etkili)
    rows, cols = img.shape[:2]
    src_points = np.float32([[0,0], [cols-1,0], [0,rows-1], [cols-1,rows-1]])
    
    # GÜNCELLENDİ: Perspektif bozulmasını artırdık (%15 -> %25)
    offset = cols * 0.25 
    dst_points = np.float32([
        [np.random.uniform(0, offset), np.random.uniform(0, offset)],
        [cols - 1 - np.random.uniform(0, offset), np.random.uniform(0, offset)],
        [np.random.uniform(0, offset), rows - 1 - np.random.uniform(0, offset)],
        [cols - 1 - np.random.uniform(0, offset), rows - 1 - np.random.uniform(0, offset)]
    ])
    M = cv2.getPerspectiveTransform(src_points, dst_points)
    return cv2.warpPerspective(img, M, (cols, rows), borderValue=(BACKGROUND_COLOR, BACKGROUND_COLOR, BACKGROUND_COLOR))

def custom_preprocessing(img):
    img = img.astype('uint8')
    
    # 1. AĞIR PERSPEKTİF VE EĞME
    if random.random() > 0.3: # GÜNCELLENDİ: Artık %70 ihtimalle uygulanıyor
        img = add_perspective(img)

    # 2. AĞIR EROSION/DILATION (Mürekkep dağılması veya silikleşme)
    min_dim = min(img.shape[:2])
    # GÜNCELLENDİ: Kernel boyutunu büyüttük, daha kaba işlem yapacak
    kernel_size = 3 if min_dim > 50 else 2 
    kernel_morph = np.ones((kernel_size, kernel_size), np.uint8)
    
    rand_val = random.random()
    if rand_val < 0.35: 
        img = cv2.dilate(img, kernel_morph, iterations=random.choice([1, 2])) # GÜNCELLENDİ: Bazen 2 kere kalınlaştır
    elif rand_val < 0.60 and min_dim > 30: 
        img = cv2.erode(img, kernel_morph, iterations=1)

    # 3. GÜÇLÜ GÜRÜLTÜ (Daha kirli görüntü)
    if random.random() > 0.4: # GÜNCELLENDİ: %60 ihtimalle gürültü ekle
        s_vs_p = 0.5
        amount = 0.02 # GÜNCELLENDİ: Gürültü miktarı 5 kat artırıldı (0.004 -> 0.02)
        
        # Salt
        num_salt = np.ceil(amount * img.size * s_vs_p)
        coords = [np.random.randint(0, i - 1, int(num_salt)) for i in img.shape]
        img[tuple(coords)] = 255
        # Pepper
        num_pepper = np.ceil(amount * img.size * (1. - s_vs_p))
        coords = [np.random.randint(0, i - 1, int(num_pepper)) for i in img.shape]
        img[tuple(coords)] = 0

    # 4. AĞIR BULANIKLIK (Blur)
    # GÜNCELLENDİ: İhtimal %40 -> %70'e çıktı. Kernel boyutları büyüdü (daha bulanık).
    if random.random() > 0.3: 
        k_size = random.choice([5, 7, 9]) 
        img = cv2.GaussianBlur(img, (k_size, k_size), 0)

    # 5. EKSTRA: DÜŞÜK ÇÖZÜNÜRLÜK SİMÜLASYONU (Pikselleşme)
    # GÜNCELLENDİ: Resmi küçültüp geri büyüterek kaliteyi bozuyoruz.
    if random.random() > 0.5:
        h, w = img.shape[:2]
        factor = random.uniform(0.3, 0.6) # %30-%60 oranında küçült
        small = cv2.resize(img, (int(w*factor), int(h*factor)), interpolation=cv2.INTER_NEAREST)
        img = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)

    return img.astype('float32')

# --- DAHA AGRESİF AUGMENTATION PARAMETRELERİ ---
datagen = ImageDataGenerator(
    rotation_range=20,       # GÜNCELLENDİ: 10 -> 20 derece (Daha yamuk)
    width_shift_range=0.2,   # GÜNCELLENDİ: %10 -> %20 kaydırma
    height_shift_range=0.2,  # GÜNCELLENDİ: %10 -> %20 kaydırma
    shear_range=0.25,        # GÜNCELLENDİ: Daha fazla yatırma/italiklik
    zoom_range=[0.7, 1.3],   # GÜNCELLENDİ: Hem çok uzak hem çok yakın
    fill_mode='constant',
    cval=BACKGROUND_COLOR,
    preprocessing_function=custom_preprocessing
)



def augment_images():
    if not os.path.exists(input_folder):
        print(f"Hata: '{input_folder}' klasörü bulunamadı!")
        return

    print(f"İşlem başlıyor: {input_folder} -> {output_folder}")
    total_generated = 0
    
    for root, dirs, files in os.walk(input_folder):
        for file in files:
            if file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                img_path = os.path.join(root, file)
                
                # Çıktı klasör yapısını aynen kopyala
                relative_path = os.path.relpath(root, input_folder)
                target_dir = os.path.join(output_folder, relative_path)
                
                if not os.path.exists(target_dir):
                    os.makedirs(target_dir)

                try:
                    # Görüntüyü yükle
                    img = load_img(img_path) 
                    x = img_to_array(img)
                    x = x.reshape((1,) + x.shape) # (1, H, W, 3) formatına getir

                    i = 0
                    for batch in datagen.flow(x, batch_size=1,
                                              save_to_dir=target_dir,
                                              save_prefix='aug',
                                              save_format='png'):
                        i += 1
                        total_generated += 1
                        if i >= aug_count:
                            break
                            
                except Exception as e:
                    print(f"Hata ({file}): {e}")

    print(f"\nTamamlandı! Toplam {total_generated} yeni görsel oluşturuldu.")

if __name__ == "__main__":
    augment_images()