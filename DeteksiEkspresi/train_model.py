import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Model
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam

# =================================================================
# PENGATURAN AWAL
# =================================================================
train_dir = 'train'
test_dir = 'test'

# UKURAN GAMBAR DIPERBESAR KE UKURAN STANDAR (96x96)
img_height = 96
img_width = 96
batch_size = 64
# =================================================================

# 1. MEMUAT DATASET DENGAN KONFIGURASI BARU
print("Membaca dataset untuk Transfer Learning...")
train_dataset = tf.keras.utils.image_dataset_from_directory(
    train_dir,
    labels='inferred',
    label_mode='categorical',
    image_size=(img_height, img_width),
    color_mode='rgb',
    batch_size=batch_size,
    shuffle=True
)

test_dataset = tf.keras.utils.image_dataset_from_directory(
    test_dir,
    labels='inferred',
    label_mode='categorical',
    image_size=(img_height, img_width),
    color_mode='rgb',
    batch_size=batch_size
)

class_names = train_dataset.class_names
print("="*30)
print("KELAS EMOSI YANG DITEMUKAN:", class_names)
print("="*30)

# 2. MEMBANGUN MODEL DENGAN TRANSFER LEARNING
print("Membangun model dengan MobileNetV2...")
base_model = MobileNetV2(input_shape=(img_height, img_width, 3),
                         include_top=False,
                         weights='imagenet')
base_model.trainable = False

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation='relu')(x)
x = Dropout(0.5)(x)
predictions = Dense(len(class_names), activation='softmax')(x)
model = Model(inputs=base_model.input, outputs=predictions)

# 3. TAHAP 1: TRAINING AWAL (HANYA 'HEAD' MODEL)
print("Memulai Tahap 1: Training Awal...")
model.compile(optimizer=Adam(learning_rate=0.001), loss='categorical_crossentropy', metrics=['accuracy'])
early_stopping = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

history = model.fit(
    train_dataset,
    validation_data=test_dataset,
    epochs=100, # Epochs singkat untuk tahap pertama
    callbacks=[early_stopping]
)

# 4. TAHAP 2: FINE-TUNING
print("\nMemulai Tahap 2: Fine-Tuning...")
base_model.trainable = True # Cairkan seluruh base model

# Bekukan sebagian besar lapisan bawah, latih hanya 30 lapisan teratas
for layer in base_model.layers[:-30]:
    layer.trainable = False

# Re-compile model dengan learning rate yang SANGAT KECIL
model.compile(optimizer=Adam(learning_rate=1e-5), loss='categorical_crossentropy', metrics=['accuracy'])

# Lanjutkan training dari state sebelumnya
history_fine = model.fit(
    train_dataset,
    validation_data=test_dataset,
    epochs=50, # Beri lebih banyak waktu untuk fine-tuning
    initial_epoch=history.epoch[-1] + 1, # Lanjutkan dari epoch terakhir tahap 1
    callbacks=[early_stopping]
)

# 5. MENYIMPAN MODEL FINAL
print("Menyimpan model final...")
model.save('emotion_detector_finetuned.h5')
print("="*30)
print("Model berhasil disimpan sebagai 'emotion_detector_finetuned.h5'")
print("="*30)