import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.models import Sequential
import pathlib
import os
import pickle
import time

tf.config.threading.set_intra_op_parallelism_threads(8)
tf.config.threading.set_inter_op_parallelism_threads(8)

print(f"TensorFlow Version: {tf.__version__}")
print(f"GPU: {len(tf.config.list_physical_devices('GPU'))} adet")

data_dir = pathlib.Path("augment")
batch_size = 32
img_height = 128  
img_width = 128
epochs = 100

if not data_dir.exists():
    raise SystemExit(f"HATA: '{data_dir}' klasörü bulunamadı!")

class_names_sorted = sorted([p.name for p in data_dir.iterdir() if p.is_dir() and not p.name.startswith('.')])

if len(class_names_sorted) == 0:
    raise SystemExit(f"HATA: '{data_dir}' içinde sınıf klasörü bulunamadı!")

print(f"SINIFLAR ({len(class_names_sorted)} adet): {class_names_sorted[:5]}... ")

train_ds = tf.keras.utils.image_dataset_from_directory(
  data_dir,
  validation_split=0.2,
  subset="training",
  seed=123,
  image_size=(img_height, img_width),
  batch_size=batch_size,
  class_names=class_names_sorted,
  color_mode='grayscale'  
)

val_ds = tf.keras.utils.image_dataset_from_directory(
  data_dir,
  validation_split=0.2,
  subset="validation",
  seed=123,
  image_size=(img_height, img_width),
  batch_size=batch_size,
  class_names=class_names_sorted,
  color_mode='grayscale' 
)

class_names = class_names_sorted
num_classes = len(class_names)

# Sınıf kaydet
with open('sinif_isimleri.pkl', 'wb') as f:
    pickle.dump(class_names, f)

with open('siniflar.txt', 'w', encoding='utf-8') as f:
    for name in class_names:
        f.write(name + '\n')

print("✅ Sınıf listeleri kaydedildi.")


AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

model = Sequential([

    layers.Input(shape=(img_height, img_width, 1)),
    

    layers.Rescaling(1./255),
    

    layers.Conv2D(32, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    

    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    

    layers.Flatten(), 
    layers.Dense(64, activation='relu'),
    layers.Dense(num_classes, activation='softmax')
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001,  
        beta_1=0.9,
        beta_2=0.999
    ),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()


checkpoint = tf.keras.callbacks.ModelCheckpoint(
    filepath='128.h5',
    save_best_only=True,
    monitor='val_accuracy',
    mode='max',
    verbose=1
)

early_stop = tf.keras.callbacks.EarlyStopping(
    monitor='val_loss',
    patience=20, 
    restore_best_weights=True,
    verbose=1
)






start = time.time()

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=epochs,
    callbacks=[checkpoint, early_stop]
)

elapsed = (time.time() - start) / 60


acc = history.history['accuracy']
val_acc = history.history['val_accuracy']
loss = history.history['loss']
val_loss = history.history['val_loss']

plt.figure(figsize=(14, 6))

plt.subplot(1, 2, 1)
plt.plot(acc, 'b-', label='Train', linewidth=2)
plt.plot(val_acc, 'r-', label='Validation', linewidth=2)
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.title('Accuracy (Grayscale - Anti-Overfitting)')
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
plt.plot(loss, 'b-', label='Train', linewidth=2)
plt.plot(val_loss, 'r-', label='Validation', linewidth=2)
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.title('Loss (Grayscale - Anti-Overfitting)')
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# SONUÇLAR
print("\n" + "="*60)
print("🏁 EĞİTİM BİTTİ!")
print("="*60)
print(f"⏱️  Toplam Süre: {elapsed:.1f} dakika")
print(f"⏱️  Epoch Başına: {elapsed/len(acc):.1f} dakika")
print(f"📊 En İyi Val Accuracy: {max(val_acc):.4f}")
print(f"📉 En Düşük Val Loss: {min(val_loss):.4f}")
print(f"💾 Model: 128.h5")
print("="*60)



