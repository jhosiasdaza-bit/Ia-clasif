# train.py - VERSIÓN CORREGIDA Y FUNCIONAL
import os
import sys

# Agregar el directorio actual al path para imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib.pyplot as plt
import tensorflow as tf
import numpy as np
from datetime import datetime

print("=" * 70)
print("🚀 ENTRENAMIENTO DEFINITIVO - CLASIFICACIÓN DE RESIDUOS")
print("=" * 70)

# ==================== CONFIGURACIÓN ====================
# Rutas absolutas
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data", "trashnet")
MODEL_DIR = os.path.join(BASE_DIR, "models")

# Crear directorios necesarios
os.makedirs(MODEL_DIR, exist_ok=True)

# Parámetros
IMG_HEIGHT = 224
IMG_WIDTH = 224
BATCH_SIZE = 32
CLASS_NAMES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
NUM_CLASSES = len(CLASS_NAMES)

# Hiperparámetros OPTIMIZADOS
EPOCHS = 50
LEARNING_RATE = 0.0001
PATIENCE = 10

print(f"📅 Inicio: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print(f"📁 Dataset: {DATA_DIR}")
print(f"📁 Modelos: {MODEL_DIR}")
print(f"📊 Clases: {CLASS_NAMES}")
print()

# ==================== 1. CARGAR DATASET ====================
print("📂 Cargando dataset...")

def create_datasets_simple():
    """Crea datasets usando la API simple de Keras"""
    # Dataset de entrenamiento (80%)
    train_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR,
        validation_split=0.2,
        subset="training",
        seed=42,
        image_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        label_mode='int',  # Enteros, no one-hot
        shuffle=True
    )
    
    # Dataset de validación (20%)
    val_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR,
        validation_split=0.2,
        subset="validation",
        seed=42,
        image_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        label_mode='int',
        shuffle=False
    )
    
    # Optimizar datasets
    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.cache().prefetch(buffer_size=AUTOTUNE)
    val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)
    
    return train_ds, val_ds

try:
    train_ds, val_ds = create_datasets_simple()
    print(f"✅ Dataset cargado correctamente")
    print(f"   Batch entrenamiento: {len(train_ds)}")
    print(f"   Batch validación: {len(val_ds)}")
    print(f"   Total imágenes entrenamiento: {len(train_ds) * BATCH_SIZE}")
    print(f"   Total imágenes validación: {len(val_ds) * BATCH_SIZE}")
except Exception as e:
    print(f"❌ Error cargando dataset: {e}")
    sys.exit(1)

# ==================== 2. DATA AUGMENTATION ====================
print("\n🎨 Configurando data augmentation...")

data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.1),
    tf.keras.layers.RandomZoom(0.2),
    tf.keras.layers.RandomContrast(0.1),
    tf.keras.layers.RandomBrightness(0.1),
], name="data_augmentation")

print("✅ Data augmentation configurada")

# ==================== 3. CONSTRUIR MODELO ====================
print("\n🧠 Construyendo modelo...")

def build_simple_model():
    """Construye un modelo simple pero efectivo"""
    # 1. Capa de entrada
    inputs = tf.keras.Input(shape=(IMG_HEIGHT, IMG_WIDTH, 3))
    
    # 2. Data augmentation
    x = data_augmentation(inputs)
    
    # 3. Preprocesamiento para MobileNetV2
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
    
    # 4. Modelo base (MobileNetV2 congelado inicialmente)
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(IMG_HEIGHT, IMG_WIDTH, 3),
        include_top=False,
        weights="imagenet",
        pooling='avg'  # Global average pooling automático
    )
    base_model.trainable = False  # Congelar inicialmente
    
    x = base_model(x, training=False)
    
    # 5. Capas personalizadas
    x = tf.keras.layers.Dropout(0.4)(x)
    x = tf.keras.layers.Dense(128, activation='relu')(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    
    # 6. Capa de salida
    outputs = tf.keras.layers.Dense(NUM_CLASSES, activation='softmax')(x)
    
    # Crear modelo
    model = tf.keras.Model(inputs, outputs, name="TrashNet_Simple")
    
    return model, base_model

# Construir modelo
model, base_model = build_simple_model()

# ==================== 4. COMPILAR MODELO ====================
print("⚙️ Compilando modelo...")

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
    loss=tf.keras.losses.SparseCategoricalCrossentropy(),
    metrics=['accuracy']  # Métricas simples para evitar errores
)

# Mostrar resumen
model.summary()

# ==================== 5. CALLBACKS ====================
print("🔧 Configurando callbacks...")

callbacks = [
    # Early Stopping
    tf.keras.callbacks.EarlyStopping(
        monitor='val_accuracy',
        patience=PATIENCE,
        restore_best_weights=True,
        verbose=1,
        mode='max'
    ),
    
    # Guardar mejor modelo
    tf.keras.callbacks.ModelCheckpoint(
        filepath=os.path.join(MODEL_DIR, "best_model.h5"),
        monitor='val_accuracy',
        save_best_only=True,
        save_weights_only=False,
        verbose=1,
        mode='max'
    ),
    
    # Reducir learning rate si se estanca
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=5,
        min_lr=1e-6,
        verbose=1,
        mode='min'
    ),
    
    # Guardar logs en CSV
    tf.keras.callbacks.CSVLogger(
        os.path.join(MODEL_DIR, "training_log.csv"),
        separator=',',
        append=False
    )
]

# ==================== 6. ENTRENAMIENTO INICIAL ====================
print("\n" + "=" * 70)
print("🔥 FASE 1: ENTRENAMIENTO INICIAL (capas base congeladas)")
print("=" * 70)

history_phase1 = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks,
    verbose=1
)

# ==================== 7. FINE-TUNING ====================
print("\n" + "=" * 70)
print("🔧 FASE 2: FINE-TUNING (descongelar capas base)")
print("=" * 70)

# Descongelar las últimas capas del modelo base
base_model.trainable = True

# Congelar primeras capas, descongelar últimas
for layer in base_model.layers[:100]:
    layer.trainable = False
for layer in base_model.layers[100:]:
    layer.trainable = True

print(f"✅ Capas descongeladas: {sum([1 for l in base_model.layers if l.trainable])}/{len(base_model.layers)}")

# Recompilar con learning rate más bajo para fine-tuning
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE / 10),
    loss=tf.keras.losses.SparseCategoricalCrossentropy(),
    metrics=['accuracy']
)

# Fine-tuning por pocas épocas
history_phase2 = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=20,  # Pocas épocas para fine-tuning
    callbacks=callbacks,
    verbose=1
)

# ==================== 8. EVALUACIÓN FINAL ====================
print("\n" + "=" * 70)
print("📊 EVALUACIÓN FINAL")
print("=" * 70)

# Evaluar en validación
val_loss, val_accuracy = model.evaluate(val_ds, verbose=0)
print(f"✅ Accuracy final en validación: {val_accuracy:.4f} ({val_accuracy*100:.1f}%)")
print(f"✅ Loss final en validación: {val_loss:.4f}")

# ==================== 9. GUARDAR MODELO FINAL ====================
print("\n💾 Guardando modelo final...")

# Guardar en formato Keras (recomendado)
model.save(os.path.join(MODEL_DIR, "trashnet_final.keras"))
print(f"✅ Modelo guardado en: {os.path.join(MODEL_DIR, 'trashnet_final.keras')}")

# También guardar en formato H5 para compatibilidad
model.save(os.path.join(MODEL_DIR, "trashnet_final.h5"))
print(f"✅ Modelo guardado en: {os.path.join(MODEL_DIR, 'trashnet_final.h5')}")

# ==================== 10. GRÁFICAS ====================
print("\n📈 Generando gráficas...")

def plot_training_history(history1, history2, save_path):
    """Grafica el historial de entrenamiento de ambas fases"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Fase 1: Accuracy
    axes[0, 0].plot(history1.history['accuracy'], label='Entrenamiento', linewidth=2)
    axes[0, 0].plot(history1.history['val_accuracy'], label='Validación', linewidth=2)
    axes[0, 0].set_title('FASE 1: Accuracy (capas congeladas)')
    axes[0, 0].set_xlabel('Época')
    axes[0, 0].set_ylabel('Accuracy')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Fase 1: Loss
    axes[0, 1].plot(history1.history['loss'], label='Entrenamiento', linewidth=2)
    axes[0, 1].plot(history1.history['val_loss'], label='Validación', linewidth=2)
    axes[0, 1].set_title('FASE 1: Loss (capas congeladas)')
    axes[0, 1].set_xlabel('Época')
    axes[0, 1].set_ylabel('Loss')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Fase 2: Accuracy
    axes[1, 0].plot(history2.history['accuracy'], label='Entrenamiento', linewidth=2)
    axes[1, 0].plot(history2.history['val_accuracy'], label='Validación', linewidth=2)
    axes[1, 0].set_title('FASE 2: Accuracy (fine-tuning)')
    axes[1, 0].set_xlabel('Época')
    axes[1, 0].set_ylabel('Accuracy')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Fase 2: Loss
    axes[1, 1].plot(history2.history['loss'], label='Entrenamiento', linewidth=2)
    axes[1, 1].plot(history2.history['val_loss'], label='Validación', linewidth=2)
    axes[1, 1].set_title('FASE 2: Loss (fine-tuning)')
    axes[1, 1].set_xlabel('Época')
    axes[1, 1].set_ylabel('Loss')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

# Generar gráfica combinada
plot_training_history(
    history_phase1, 
    history_phase2,
    os.path.join(MODEL_DIR, "training_history_complete.png")
)
print(f"✅ Gráfica guardada en: {os.path.join(MODEL_DIR, 'training_history_complete.png')}")

# ==================== 11. EVALUACIÓN POR CLASE ====================
print("\n🔍 Evaluando por clase...")

def evaluate_by_class(model, dataset):
    """Evalúa el rendimiento por clase individual"""
    from collections import defaultdict
    
    # Acumuladores
    class_correct = defaultdict(int)
    class_total = defaultdict(int)
    confusion = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=int)
    
    # Iterar sobre el dataset
    for images, labels in dataset:
        # Predecir
        predictions = model.predict(images, verbose=0)
        pred_classes = np.argmax(predictions, axis=1)
        
        # Actualizar conteos
        for true, pred in zip(labels.numpy(), pred_classes):
            class_total[true] += 1
            confusion[true][pred] += 1
            
            if true == pred:
                class_correct[true] += 1
    
    # Mostrar resultados
    print("\n📊 ACCURACY POR CLASE:")
    print("-" * 40)
    
    for i, class_name in enumerate(CLASS_NAMES):
        if class_total[i] > 0:
            accuracy = class_correct[i] / class_total[i]
            print(f"{class_name:12s}: {accuracy:.2%} ({class_correct[i]}/{class_total[i]})")
        else:
            print(f"{class_name:12s}: No hay muestras")
    
    # Especialmente para vidrio
    glass_idx = CLASS_NAMES.index('glass')
    if class_total[glass_idx] > 0:
        glass_acc = class_correct[glass_idx] / class_total[glass_idx]
        print(f"\n🎯 VIDRIO: {glass_acc:.2%} ({class_correct[glass_idx]}/{class_total[glass_idx]})")
    
    return confusion

confusion_matrix = evaluate_by_class(model, val_ds)

# ==================== 12. RESUMEN FINAL ====================
print("\n" + "=" * 70)
print("🏆 RESUMEN FINAL DEL ENTRENAMIENTO")
print("=" * 70)
print(f"📅 Hora de finalización: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print(f"🎯 Accuracy final: {val_accuracy:.2%}")
print(f"📈 Épocas totales: {len(history_phase1.history['accuracy']) + len(history_phase2.history['accuracy'])}")
print(f"💾 Modelos guardados:")
print(f"   - {os.path.join(MODEL_DIR, 'trashnet_final.keras')}")
print(f"   - {os.path.join(MODEL_DIR, 'trashnet_final.h5')}")
print(f"   - {os.path.join(MODEL_DIR, 'best_model.h5')}")
print(f"📊 Logs: {os.path.join(MODEL_DIR, 'training_log.csv')}")
print(f"📈 Gráficas: {os.path.join(MODEL_DIR, 'training_history_complete.png')}")

# Comparación con el anterior
print("\n📌 COMPARACIÓN CON ENTRENAMIENTO ANTERIOR:")
print("   Anterior (modelo complejo): ~50.4% accuracy")
print(f"   Actual (modelo simple + fine-tuning): ~{val_accuracy*100:.1f}% accuracy")
print(f"   Mejora: +{(val_accuracy*100 - 50.4):.1f}%")

print("\n✅ ¡ENTRENAMIENTO COMPLETADO EXITOSAMENTE! 🎉")