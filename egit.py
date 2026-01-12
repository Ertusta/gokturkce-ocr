import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.models import Sequential
import pathlib
import os
import pickle

# --- 1. AYARLAR ---
data_dir = pathlib.Path("augment") # Augmentation yapılmış klasör
batch_size = 32
img_height = 64
img_width = 64
epochs = 100 

print(f"TensorFlow Version: {tf.__version__}")

# Klasör kontrolü
if not data_dir.exists():
    raise SystemExit(f"HATA: '{data_dir}' klasörü bulunamadı! Lütfen önce augmentation kodunu çalıştırın.")

print("Veri seti taranıyor...")

# --- GUARANTEE: Klasörlerden deterministik sınıf sırası al ---
# Bu kısım modelin her seferinde aynı harfe aynı ID'yi vermesini garanti eder.
class_names_sorted = sorted([p.name for p in data_dir.iterdir() if p.is_dir() and not p.name.startswith('.')])

if len(class_names_sorted) == 0:
    raise SystemExit(f"HATA: '{data_dir}' içinde sınıf klasörü bulunamadı!")

print(f"BELİRLENEN SINIF SIRASI ({len(class_names_sorted)} sınıf):")
print(class_names_sorted)

# --- 2. VERİ YÜKLEME ---
# Eğitim Seti
train_ds = tf.keras.utils.image_dataset_from_directory(
  data_dir,
  validation_split=0.2,
  subset="training",
  seed=123,
  image_size=(img_height, img_width),
  batch_size=batch_size,
  class_names=class_names_sorted # Sıralamayı zorunlu kılıyoruz
)

# Doğrulama Seti
val_ds = tf.keras.utils.image_dataset_from_directory(
  data_dir,
  validation_split=0.2,
  subset="validation",
  seed=123,
  image_size=(img_height, img_width),
  batch_size=batch_size,
  class_names=class_names_sorted
)

# Sınıf isimlerini kaydetme (Tahmin aşamasında gerekli)
class_names = class_names_sorted
num_classes = len(class_names)

# 1) Pickle olarak kaydet (Python için)
with open('sinif_isimleri.pkl', 'wb') as f:
    pickle.dump(class_names, f)

# 2) TXT olarak kaydet (Gözle kontrol için)
with open('siniflar.txt', 'w', encoding='utf-8') as f:
    for name in class_names:
        f.write(name + '\n')

print("✅ Sınıf listeleri kaydedildi.")

# Performans Optimizasyonu (Cache ve Prefetch)
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

# --- 3. MODEL MİMARİSİ (GÜÇLENDİRİLMİŞ) ---
model = Sequential([
    # Giriş Katmanı
    layers.Input(shape=(img_height, img_width, 3)),
    layers.Rescaling(1./255),
    
    # 1. Blok (Özellik Çıkarımı)
    layers.Conv2D(32, 3, padding='same', activation='relu'),
    layers.BatchNormalization(), # Modeli stabilize eder ve hızlandırır
    layers.MaxPooling2D(),
    
    # 2. Blok
    layers.Conv2D(64, 3, padding='same', activation='relu'),
    layers.BatchNormalization(),
    layers.MaxPooling2D(),
    
    # 3. Blok
    layers.Conv2D(128, 3, padding='same', activation='relu'),
    layers.BatchNormalization(),
    layers.MaxPooling2D(),
    
    # 4. Blok (Derinlik arttı)
    layers.Conv2D(256, 3, padding='same', activation='relu'),
    layers.BatchNormalization(),
    layers.MaxPooling2D(),
    
    layers.Dropout(0.5), # Ezberlemeyi önlemek için
    
    layers.Flatten(),
    
    # Tam Bağlantılı Katman (Dense)
    layers.Dense(512, activation='relu'), # Kapasite artırıldı
    layers.Dropout(0.3),
    
    # Çıkış Katmanı
    layers.Dense(num_classes, activation='softmax') 
])

# --- 4. DERLEME ---
model.compile(optimizer='adam',
              loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=False),
              metrics=['accuracy'])

model.summary()

# --- 5. CALLBACKS (Geri Çağırmalar) ---
# En iyi modeli kaydet
checkpoint = tf.keras.callbacks.ModelCheckpoint(
    filepath='en_iyi_gokturkce_model.h5',
    save_best_only=True,
    monitor='val_accuracy',
    mode='max',
    verbose=1
)

# İlerleme durursa eğitimi erken bitir
early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor='val_loss',
    patience=10, # 10 epoch boyunca gelişme olmazsa dur
    restore_best_weights=True
)

# --- 6. EĞİTİM ---
print("Eğitim başlıyor...")
history = model.fit(
  train_ds,
  validation_data=val_ds,
  epochs=epochs,
  callbacks=[checkpoint, early_stopping]
)

# --- 7. SONUÇ GRAFİKLERİ ---
acc = history.history['accuracy']
val_acc = history.history['val_accuracy']
loss = history.history['loss']
val_loss = history.history['val_loss']

real_epochs = range(len(acc))

plt.figure(figsize=(12, 5))

# Başarı Grafiği
plt.subplot(1, 2, 1)
plt.plot(real_epochs, acc, label='Eğitim Başarısı (Train)')
plt.plot(real_epochs, val_acc, label='Doğrulama Başarısı (Validation)')
plt.legend(loc='lower right')
plt.title('Doğruluk (Accuracy)')
plt.grid(True)

# Kayıp Grafiği
plt.subplot(1, 2, 2)
plt.plot(real_epochs, loss, label='Eğitim Kaybı (Train)')
plt.plot(real_epochs, val_loss, label='Doğrulama Kaybı (Validation)')
plt.legend(loc='upper right')
plt.title('Kayıp (Loss)')
plt.grid(True)

plt.show()

print(f"🏁 İşlem tamamlandı. Model 'en_iyi_gokturkce_model.h5' olarak kaydedildi.")