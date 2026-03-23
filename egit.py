import pathlib
import numpy as np
import cv2
from sklearn.model_selection import train_test_split
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
import matplotlib.pyplot as plt

IMG_SIZE = 64
BATCH_SIZE = 32
EPOCHS = 100
LIST_FILE_PATH = 'siniflar.txt'
MODEL_SAVE_PATH = '64.h5'
data_dir = pathlib.Path("augment")


def resize_with_padding_gray(img, target_size):
    if len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    kernel = np.ones((2, 2), np.uint8)
    img = cv2.erode(img, kernel, iterations=1)

    _, img = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)

    if np.sum(img < 128) > np.sum(img >= 128):
        img = 255 - img

    h, w = img.shape[:2]
    safe_target = target_size * 0.7
    scale = min(safe_target / max(h, 1), safe_target / max(w, 1))
    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))

    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_NEAREST)

    canvas = np.ones((target_size, target_size), dtype=np.uint8) * 255
    y_offset = (target_size - new_h) // 2
    x_offset = (target_size - new_w) // 2
    canvas[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized

    thresh_inv = cv2.threshold(canvas, 127, 255, cv2.THRESH_BINARY_INV)[1]
    contours, _ = cv2.findContours(thresh_inv, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = (target_size * target_size) * 0.007
    for cnt in contours:
        if cv2.contourArea(cnt) < min_area:
            cv2.drawContours(canvas, [cnt], -1, 255, -1)

    return canvas[..., np.newaxis].astype('float32') / 255.0


def load_dataset(data_dir, class_names):
    X, y = [], []
    class_to_idx = {name: i for i, name in enumerate(class_names)}

    for class_name in class_names:
        class_path = data_dir / class_name
        if not class_path.is_dir():
            print(f"[UYARI] Klasör bulunamadı: {class_path}")
            continue

        for fpath in class_path.iterdir():
            if fpath.suffix.lower() not in ('.png', '.jpg', '.jpeg', '.bmp'):
                continue
            img = cv2.imread(str(fpath), cv2.IMREAD_UNCHANGED)
            if img is None:
                continue
            X.append(resize_with_padding_gray(img, IMG_SIZE))
            y.append(class_to_idx[class_name])

    return np.array(X, dtype='float32'), np.array(y, dtype='int32')


def build_model(num_classes):
    inputs = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 1))

    x = layers.Conv2D(32, (3, 3), padding='same', activation='relu')(inputs)
    x = layers.Conv2D(32, (3, 3), padding='same', activation='relu')(x)
    x = layers.MaxPooling2D()(x)

    x = layers.Conv2D(64, (3, 3), padding='same', activation='relu')(x)
    x = layers.MaxPooling2D()(x)

    x = layers.Conv2D(64, (3, 3), padding='same', activation='relu')(x)
    x = layers.MaxPooling2D()(x)

    x = layers.Conv2D(256, (3, 3), padding='same', activation='relu')(x)
    x = layers.MaxPooling2D()(x)

    x = layers.Flatten()(x)
    x = layers.Dense(256, activation='relu')(x)

    outputs = layers.Dense(num_classes, activation='softmax')(x)

    return keras.Model(inputs, outputs)


with open(LIST_FILE_PATH, 'r', encoding='utf-8') as f:
    class_names = [line.strip() for line in f.readlines()]
num_classes = len(class_names)
print(f"Toplam sınıf sayısı: {num_classes}")

print("Veri yükleniyor...")
X, y = load_dataset(data_dir, class_names)
print(f"Toplam örnek: {len(X)}, Şekil: {X.shape}")

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.15, random_state=42, stratify=y
)
print(f"Eğitim: {len(X_train)}, Doğrulama: {len(X_val)}")

y_train_cat = keras.utils.to_categorical(y_train, num_classes)
y_val_cat   = keras.utils.to_categorical(y_val,   num_classes)

datagen = keras.preprocessing.image.ImageDataGenerator(
    rotation_range=8,
    width_shift_range=0.08,
    height_shift_range=0.08,
    zoom_range=0.08,
    shear_range=0.05,
    fill_mode='constant',
    cval=1.0
)

model = build_model(num_classes)
model.summary()

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-3),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

callbacks = [
    ModelCheckpoint(MODEL_SAVE_PATH, monitor='val_accuracy', save_best_only=True, verbose=1),
    EarlyStopping(monitor='val_accuracy', patience=15, restore_best_weights=True, verbose=1)
]

history = model.fit(
    datagen.flow(X_train, y_train_cat, batch_size=BATCH_SIZE, seed=42),
    validation_data=(X_val, y_val_cat),
    epochs=EPOCHS,
    callbacks=callbacks
)

plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Eğitim')
plt.plot(history.history['val_accuracy'], label='Doğrulama')
plt.title('Doğruluk')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Eğitim')
plt.plot(history.history['val_loss'], label='Doğrulama')
plt.title('Kayıp')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

plt.tight_layout()
plt.savefig('egitim_grafigi.png', dpi=150)
plt.show()

print(f"\nModel kaydedildi: {MODEL_SAVE_PATH}")