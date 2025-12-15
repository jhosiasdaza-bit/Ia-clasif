# train_balanced_final_fixed.py - CON RUTAS CORRECTAS
import os
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime

print("=" * 70)
print("⚖️  ENTRENAMIENTO BALANCEADO - RUTAS CORREGIDAS")
print("=" * 70)

# ==================== CONFIGURACIÓN CON RUTAS ABSOLUTAS ====================
# RUTA ABSOLUTA CORRECTA
BASE_DIR = os.path.dirname(os.path.abspath(__file__))  # Directorio actual del script
DATA_DIR = os.path.join(BASE_DIR, "data", "trashnet")  # Ruta relativa desde el script
MODEL_DIR = os.path.join(BASE_DIR, "models")

print(f"📂 Directorio base: {BASE_DIR}")
print(f"📁 Dataset path: {DATA_DIR}")
print(f"📁 Models path: {MODEL_DIR}")

# Verificar que existe el dataset
if not os.path.exists(DATA_DIR):
    print(f"\n❌ ERROR: No se encuentra el dataset en: {DATA_DIR}")
    print("   Verifica que la carpeta 'data/trashnet' existe con las subcarpetas:")
    print("   - cardboard/")
    print("   - glass/")
    print("   - metal/")
    print("   - paper/")
    print("   - plastic/")
    print("   - trash/")
    
    # Intentar encontrar automáticamente
    possible_paths = [
        os.path.join(BASE_DIR, "data", "trashnet"),
        os.path.join(os.path.dirname(BASE_DIR), "data", "trashnet"),
        "data/trashnet",
        "../data/trashnet"
    ]
    
    print("\n🔍 Buscando dataset...")
    for path in possible_paths:
        if os.path.exists(path):
            print(f"   ✅ Encontrado en: {path}")
            DATA_DIR = path
            break
    else:
        print("   ❌ No se encontró el dataset en ninguna ruta común")
        exit(1)

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
CLASS_NAMES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
NUM_CLASSES = len(CLASS_NAMES)

print(f"\n📅 Inicio: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print(f"📊 Clases: {CLASS_NAMES}")

# ==================== 1. VERIFICAR ESTRUCTURA DEL DATASET ====================
print("\n📂 Verificando estructura del dataset...")

class_counts = {}
for i, class_name in enumerate(CLASS_NAMES):
    class_dir = os.path.join(DATA_DIR, class_name)
    if os.path.exists(class_dir):
        images = [f for f in os.listdir(class_dir) 
                 if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        class_counts[class_name] = len(images)
        print(f"   ✅ {class_name:12s}: {len(images)} imágenes")
    else:
        print(f"   ❌ {class_name:12s}: Carpeta no encontrada")
        class_counts[class_name] = 0

# Calcular total
total_images = sum(class_counts.values())
print(f"\n📈 Total imágenes encontradas: {total_images}")

if total_images == 0:
    print("❌ ERROR: No se encontraron imágenes en el dataset")
    exit(1)

# ==================== 2. CALCULAR PESOS BALANCEADOS ====================
print("\n⚖️  Calculando pesos balanceados...")

balanced_weights = {}
for i, class_name in enumerate(CLASS_NAMES):
    if class_name in class_counts and class_counts[class_name] > 0:
        # Peso inversamente proporcional al tamaño de la clase
        weight = total_images / (NUM_CLASSES * class_counts[class_name])
        balanced_weights[i] = weight
        print(f"   {class_name:12s}: {class_counts[class_name]} imágenes, peso = {weight:.2f}")
    else:
        balanced_weights[i] = 1.0  # Peso default si no hay imágenes
        print(f"   {class_name:12s}: 0 imágenes, peso = 1.00 (default)")

# ==================== 3. CREAR DATASETS ====================
print("\n🔄 Creando datasets...")

try:
    train_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR,
        validation_split=0.2,
        subset="training",
        seed=42,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode='int',
        shuffle=True
    )
    
    val_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR,
        validation_split=0.2,
        subset="validation",
        seed=42,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode='int',
        shuffle=False
    )
    
    print(f"✅ Datasets creados exitosamente")
    print(f"   Batch entrenamiento: {len(train_ds)}")
    print(f"   Batch validación: {len(val_ds)}")
    
except Exception as e:
    print(f"❌ Error creando datasets: {e}")
    print(f"   DATA_DIR actual: {DATA_DIR}")
    print(f"   ¿Existe el directorio? {os.path.exists(DATA_DIR)}")
    exit(1)

# ==================== 4. DATA AUGMENTATION ====================
print("\n🎨 Configurando data augmentation...")

data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.1),
    tf.keras.layers.RandomZoom(0.2),
    tf.keras.layers.RandomBrightness(0.1),
    tf.keras.layers.RandomContrast(0.1),
])

# ==================== 5. CONSTRUIR MODELO ====================
print("\n🧠 Construyendo modelo balanceado...")

def build_balanced_model():
    inputs = tf.keras.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3))
    
    # Augmentación
    x = data_augmentation(inputs)
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
    
    # Base model
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
        include_top=False,
        weights="imagenet"
    )
    base_model.trainable = False
    
    x = base_model(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.5)(x)
    x = tf.keras.layers.Dense(256, activation='relu')(x)
    x = tf.keras.layers.Dropout(0.4)(x)
    x = tf.keras.layers.Dense(128, activation='relu')(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    
    outputs = tf.keras.layers.Dense(NUM_CLASSES, activation='softmax')(x)
    
    model = tf.keras.Model(inputs, outputs, name="TrashNet_Balanced")
    return model, base_model

model, base_model = build_balanced_model()

# ==================== 6. COMPILAR ====================
print("⚙️ Compilando modelo...")

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
    loss=tf.keras.losses.SparseCategoricalCrossentropy(),
    metrics=['accuracy']
)

model.summary()

# ==================== 7. CALLBACKS ====================
print("🔧 Configurando callbacks...")

os.makedirs(MODEL_DIR, exist_ok=True)

callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor='val_accuracy',
        patience=10,
        restore_best_weights=True,
        verbose=1,
        mode='max'
    ),
    tf.keras.callbacks.ModelCheckpoint(
        filepath=os.path.join(MODEL_DIR, "best_balanced_model.h5"),
        monitor='val_accuracy',
        save_best_only=True,
        verbose=1,
        mode='max'
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=5,
        verbose=1
    )
]

# ==================== 8. ENTRENAMIENTO FASE 1 ====================
print("\n" + "=" * 70)
print("🔥 FASE 1: Entrenamiento inicial")
print("=" * 70)

history1 = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=30,  # Menos épocas inicialmente
    callbacks=callbacks,
    class_weight=balanced_weights,
    verbose=1
)

# ==================== 9. EVALUACIÓN INTERMEDIA ====================
print("\n📊 Evaluación intermedia...")
val_loss, val_acc = model.evaluate(val_ds, verbose=0)
print(f"   Accuracy después de fase 1: {val_acc:.4f} ({val_acc*100:.1f}%)")

# Evaluación rápida por clase
print("\n🔍 Accuracy por clase (fase 1):")
y_true = []
y_pred = []

for images, labels in val_ds:
    preds = model.predict(images, verbose=0)
    pred_classes = np.argmax(preds, axis=1)
    y_true.extend(labels.numpy())
    y_pred.extend(pred_classes)

y_true = np.array(y_true)
y_pred = np.array(y_pred)

for i, class_name in enumerate(CLASS_NAMES):
    mask = y_true == i
    if np.sum(mask) > 0:
        acc = np.mean(y_pred[mask] == i)
        print(f"   {class_name:12s}: {acc:.2%}")

# ==================== 10. FINE-TUNING (OPCIONAL) ====================
print("\n" + "=" * 70)
print("🔧 FASE 2: Fine-tuning (opcional)")
print("=" * 70)

continuar = input("¿Continuar con fine-tuning? (s/n): ").lower().strip()
if continuar == 's':
    # Descongelar últimas capas
    base_model.trainable = True
    for layer in base_model.layers[:130]:
        layer.trainable = False
    
    print(f"✅ Capas entrenables: {sum([1 for l in base_model.layers if l.trainable])}/{len(base_model.layers)}")
    
    # Recompilar
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.00001),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=['accuracy']
    )
    
    # Fine-tuning
    history2 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=15,
        callbacks=callbacks,
        class_weight=balanced_weights,
        verbose=1
    )
    
    # Evaluación final
    val_loss, val_acc = model.evaluate(val_ds, verbose=0)
    print(f"\n✅ Accuracy final después de fine-tuning: {val_acc:.4f} ({val_acc*100:.1f}%)")
else:
    print("⏭️  Saltando fine-tuning")
    history2 = None

# ==================== 11. GUARDAR MODELO ====================
print("\n💾 Guardando modelo...")
model.save(os.path.join(MODEL_DIR, "trashnet_balanced_final.keras"))
print(f"✅ Modelo guardado en: {os.path.join(MODEL_DIR, 'trashnet_balanced_final.keras')}")

# ==================== 12. GRÁFICAS ====================
print("\n📈 Generando gráficas...")

plt.figure(figsize=(12, 4))

# Accuracy
plt.subplot(1, 2, 1)
plt.plot(history1.history['accuracy'], label='Train', linewidth=2)
plt.plot(history1.history['val_accuracy'], label='Val', linewidth=2)
if history2:
    plt.plot(range(len(history1.history['accuracy']), 
                   len(history1.history['accuracy']) + len(history2.history['accuracy'])), 
             history2.history['accuracy'], label='Train FT', linestyle='--')
    plt.plot(range(len(history1.history['val_accuracy']), 
                   len(history1.history['val_accuracy']) + len(history2.history['val_accuracy'])), 
             history2.history['val_accuracy'], label='Val FT', linestyle='--')
plt.title('Accuracy - Entrenamiento Balanceado')
plt.xlabel('Época')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True, alpha=0.3)

# Loss
plt.subplot(1, 2, 2)
plt.plot(history1.history['loss'], label='Train', linewidth=2)
plt.plot(history1.history['val_loss'], label='Val', linewidth=2)
if history2:
    plt.plot(range(len(history1.history['loss']), 
                   len(history1.history['loss']) + len(history2.history['loss'])), 
             history2.history['loss'], label='Train FT', linestyle='--')
    plt.plot(range(len(history1.history['val_loss']), 
                   len(history1.history['val_loss']) + len(history2.history['val_loss'])), 
             history2.history['val_loss'], label='Val FT', linestyle='--')
plt.title('Loss - Entrenamiento Balanceado')
plt.xlabel('Época')
plt.ylabel('Loss')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(MODEL_DIR, 'balanced_results.png'), dpi=150, bbox_inches='tight')
print(f"✅ Gráficas guardadas en: {os.path.join(MODEL_DIR, 'balanced_results.png')}")

# ==================== 13. RESUMEN FINAL ====================
print("\n" + "=" * 70)
print("🏆 RESUMEN FINAL")
print("=" * 70)
print(f"📅 Finalizado: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print(f"🎯 Accuracy final: {val_acc:.1%}")
print(f"📈 Total épocas: {len(history1.history['accuracy']) + (len(history2.history['accuracy']) if history2 else 0)}")
print(f"\n📊 Distribución original:")
for class_name in CLASS_NAMES:
    print(f"   {class_name:12s}: {class_counts.get(class_name, 0)} imágenes")
print(f"\n⚖️  Pesos utilizados:")
for i, class_name in enumerate(CLASS_NAMES):
    print(f"   {class_name:12s}: {balanced_weights.get(i, 1.0):.2f}")

print(f"\n💾 Modelo guardado: trashnet_balanced_final.keras")
print(f"📁 Directorio: {MODEL_DIR}")

print("\n✅ ¡ENTRENAMIENTO COMPLETADO EXITOSAMENTE! 🎉")