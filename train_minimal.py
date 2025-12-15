# train_minimal.py - ENTRENAMIENTO MÍNIMO PERO FUNCIONAL
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # Reducir logs

import tensorflow as tf
import numpy as np
from datetime import datetime

print("🚀 ENTRENAMIENTO MÍNIMO V1")
print("=" * 50)

# Configuración
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 30
DATA_DIR = "data/trashnet"
CLASS_NAMES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]

# 1. Cargar dataset
print("📂 Cargando dataset...")
train_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="training",
    seed=42,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode='int'
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="validation",
    seed=42,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode='int'
)

print(f"✅ Clases encontradas: {train_ds.class_names}")
print(f"✅ Batch entrenamiento: {len(train_ds)}")
print(f"✅ Batch validación: {len(val_ds)}")

# 2. Data augmentation simple
data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.1),
    tf.keras.layers.RandomZoom(0.2),
])

# 3. Modelo simple pero efectivo
print("🧠 Construyendo modelo...")
base_model = tf.keras.applications.MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights="imagenet"
)
base_model.trainable = False  # Congelar inicialmente

inputs = tf.keras.Input(shape=(224, 224, 3))
x = data_augmentation(inputs)
x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
x = base_model(x, training=False)
x = tf.keras.layers.GlobalAveragePooling2D()(x)
x = tf.keras.layers.Dropout(0.3)(x)
x = tf.keras.layers.Dense(128, activation='relu')(x)
x = tf.keras.layers.Dropout(0.2)(x)
outputs = tf.keras.layers.Dense(6, activation='softmax')(x)

model = tf.keras.Model(inputs, outputs)

# 4. Compilar SIN métricas complicadas
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
    loss=tf.keras.losses.SparseCategoricalCrossentropy(),
    metrics=['accuracy']  # SOLO accuracy
)

model.summary()

# 5. Callbacks simples
callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor='val_accuracy',
        patience=10,
        restore_best_weights=True
    ),
    tf.keras.callbacks.ModelCheckpoint(
        filepath="models/minimal_model.h5",
        monitor='val_accuracy',
        save_best_only=True
    )
]

# 6. Entrenar
print("\n🔥 INICIANDO ENTRENAMIENTO...")
print("=" * 50)

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks,
    verbose=1
)

# 7. Resultados
print("\n📊 RESULTADOS FINALES:")
val_loss, val_acc = model.evaluate(val_ds, verbose=0)
print(f"   Validación - Loss: {val_loss:.4f}, Accuracy: {val_acc:.4f} ({val_acc*100:.1f}%)")

# 8. Guardar
os.makedirs("models", exist_ok=True)
model.save("models/trashnet_minimal.keras")
print(f"\n💾 Modelo guardado en: models/trashnet_minimal.keras")

# 9. Comparación con anterior
if os.path.exists("models/trashnet_mobilenetv2.h5"):
    print("\n📈 COMPARACIÓN CON MODELO ANTERIOR:")
    print("   Anterior: ~50.4% accuracy, vidrio 42.9%")
    print(f"   Actual:   ~{val_acc*100:.1f}% accuracy")