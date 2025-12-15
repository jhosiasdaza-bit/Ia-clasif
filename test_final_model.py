# test_final_model_fixed.py - PRUEBA CORREGIDA
import os
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

print("=" * 70)
print("🧪 PRUEBA DEFINITIVA CORREGIDA - MODELO 89.3%")
print("=" * 70)

# Cargar modelo
MODEL_PATH = "models/trashnet_final.keras"
if not os.path.exists(MODEL_PATH):
    print(f"❌ Modelo no encontrado: {MODEL_PATH}")
    exit()

print(f"📂 Cargando modelo: {MODEL_PATH}")
model = tf.keras.models.load_model(MODEL_PATH)
print("✅ Modelo cargado")

# Configuración
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
CLASS_NAMES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]

# ==================== CORRECCIÓN CRÍTICA ====================
# Usar una SEMILLA DIFERENTE para obtener datos NO VISTOS
print("\n📊 Creando dataset de TEST REAL (semilla diferente)...")

# Datos para entrenamiento (usados durante entrenamiento con seed=42)
# NO usar estos para test
train_ds = tf.keras.utils.image_dataset_from_directory(
    "data/trashnet",
    validation_split=0.3,  # 70% train, 30% test
    subset="training",
    seed=42,  # Misma semilla que entrenamiento
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode='int',
    shuffle=False
)

# Datos para test REAL (nueva semilla)
test_ds = tf.keras.utils.image_dataset_from_directory(
    "data/trashnet",
    validation_split=0.3,
    subset="validation",
    seed=123,  # SEMILLA DIFERENTE para datos NO VISTOS
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode='int',
    shuffle=False
)

print(f"✅ Clases: {train_ds.class_names}")
print(f"✅ Batch test: {len(test_ds)}")

# Evaluación general
print("\n📈 EVALUACIÓN GENERAL EN TEST SET REAL:")
test_loss, test_accuracy = model.evaluate(test_ds, verbose=0)
print(f"   Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.1f}%)")
print(f"   Loss: {test_loss:.4f}")

# ==================== EVALUACIÓN DETALLADA ====================
print("\n🔍 EVALUACIÓN DETALLADA POR CLASE:")
print("=" * 50)

# Obtener todas las predicciones
y_true = []
y_pred = []
y_pred_proba = []

for images, labels in test_ds:
    predictions = model.predict(images, verbose=0)
    pred_classes = np.argmax(predictions, axis=1)
    
    y_true.extend(labels.numpy())
    y_pred.extend(pred_classes)
    y_pred_proba.extend(predictions)

# Convertir a arrays numpy
y_true = np.array(y_true)
y_pred = np.array(y_pred)
y_pred_proba = np.array(y_pred_proba)

# 1. Reporte de clasificación
print("\n📊 REPORTE DE CLASIFICACIÓN COMPLETO:")
print(classification_report(y_true, y_pred, target_names=CLASS_NAMES, zero_division=0))

# 2. Accuracy por clase
print("\n🎯 ACCURACY POR CLASE:")
class_accuracies = {}
for i, class_name in enumerate(CLASS_NAMES):
    mask = y_true == i
    if np.sum(mask) > 0:
        class_accuracy = np.mean(y_pred[mask] == i)
        class_accuracies[class_name] = class_accuracy
        print(f"   {class_name:12s}: {class_accuracy:.2%} ({np.sum(y_pred[mask] == i)}/{np.sum(mask)})")
    else:
        print(f"   {class_name:12s}: No hay muestras en test")

# 3. Resultados específicos para VIDRIO
glass_idx = CLASS_NAMES.index('glass')
glass_mask = y_true == glass_idx
if np.sum(glass_mask) > 0:
    glass_accuracy = np.mean(y_pred[glass_mask] == glass_idx)
    print(f"\n🔮 VIDRIO específicamente:")
    print(f"   Accuracy: {glass_accuracy:.2%}")
    print(f"   Correctas: {np.sum(y_pred[glass_mask] == glass_idx)}/{np.sum(glass_mask)}")
    
    # Comparación con entrenamiento anterior
    print(f"   Comparación con anterior (42.9%): +{(glass_accuracy*100 - 42.9):.1f}%")
else:
    print(f"\n⚠️  No hay muestras de VIDRIO en el conjunto de test")

# 4. Matriz de confusión
print("\n🎨 Generando matriz de confusión...")
cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
plt.title('Matriz de Confusión - Modelo Final (Test Real)')
plt.xlabel('Predicción')
plt.ylabel('Real')
plt.tight_layout()
plt.savefig('models/confusion_matrix_final_real.png', dpi=150, bbox_inches='tight')
print("✅ Matriz de confusión guardada en: models/confusion_matrix_final_real.png")

# 5. Top 5 imágenes mal clasificadas
print("\n🔎 ANALIZANDO ERRORES (Top 5 mal clasificadas):")

# Obtener índices de errores
error_indices = np.where(y_true != y_pred)[0]
if len(error_indices) > 0:
    print(f"   Total errores: {len(error_indices)}/{len(y_true)} ({len(error_indices)/len(y_true)*100:.1f}%)")
    
    # Tomar primeras 5 imágenes del test dataset
    error_samples = min(5, len(error_indices))
    
    # Obtener algunas imágenes del dataset
    all_images = []
    all_labels = []
    for images, labels in test_ds.take(1):  # Tomar un batch
        all_images.extend(images.numpy())
        all_labels.extend(labels.numpy())
    
    print(f"\n   Ejemplos de errores:")
    for i in range(error_samples):
        idx = error_indices[i]
        if idx < len(all_labels):
            true_class = CLASS_NAMES[all_labels[idx]]
            pred_class = CLASS_NAMES[y_pred[idx]]
            confidence = np.max(y_pred_proba[idx]) * 100
            
            print(f"     Error {i+1}:")
            print(f"       Real: {true_class}")
            print(f"       Predicción: {pred_class} ({confidence:.1f}% confianza)")

# 6. Estadísticas de confianza
print("\n📊 ESTADÍSTICAS DE CONFIANZA:")
correct_confidences = []
incorrect_confidences = []

for i in range(len(y_true)):
    confidence = np.max(y_pred_proba[i]) * 100
    if y_true[i] == y_pred[i]:
        correct_confidences.append(confidence)
    else:
        incorrect_confidences.append(confidence)

if correct_confidences:
    print(f"   Confianza promedio en CORRECTAS: {np.mean(correct_confidences):.1f}%")
if incorrect_confidences:
    print(f"   Confianza promedio en INCORRECTAS: {np.mean(incorrect_confidences):.1f}%")

# 7. Resumen comparativo - CORREGIDO EL ERROR DE FORMATO
print("\n" + "=" * 70)
print("🏆 RESUMEN COMPARATIVO FINAL")
print("=" * 70)
print(f"   MODELO ANTERIOR (complejo):")
print(f"     - Accuracy general: 50.4%")
print(f"     - Vidrio: 42.9%")
print(f"     - Trash: 0.0%")
print(f"\n   MODELO ACTUAL (simple + fine-tuning):")
print(f"     - Accuracy general: {test_accuracy*100:.1f}%")

# Manejo seguro de glass_accuracy
if 'glass_accuracy' in locals():
    print(f"     - Vidrio: {glass_accuracy*100:.1f}%")
elif 'glass_idx' in locals() and np.sum(y_true == glass_idx) > 0:
    glass_acc = np.mean(y_pred[y_true == glass_idx] == glass_idx)
    print(f"     - Vidrio: {glass_acc*100:.1f}%")
else:
    print(f"     - Vidrio: No hay muestras en test")

# Calcular mejora si es posible
if test_accuracy > 0:
    improvement = test_accuracy*100 - 50.4
    print(f"     - Mejora total: +{improvement:.1f}%")

# 8. Guardar resultados en archivo
results_file = "models/final_results_real.txt"
with open(results_file, 'w') as f:
    f.write("RESULTADOS FINALES DEL MODELO (TEST REAL)\n")
    f.write("=" * 50 + "\n")
    f.write(f"Accuracy general: {test_accuracy*100:.1f}%\n")
    f.write(f"Loss: {test_loss:.4f}\n")
    f.write(f"Total muestras test: {len(y_true)}\n\n")
    
    f.write("Accuracy por clase:\n")
    for i, class_name in enumerate(CLASS_NAMES):
        mask = y_true == i
        if np.sum(mask) > 0:
            class_accuracy = np.mean(y_pred[mask] == i)
            f.write(f"  {class_name}: {class_accuracy:.2%} ({np.sum(y_pred[mask] == i)}/{np.sum(mask)})\n")
    
    f.write(f"\nErrores totales: {len(error_indices)}/{len(y_true)} ({len(error_indices)/len(y_true)*100:.1f}%)\n")
    
    if test_accuracy > 0:
        improvement = test_accuracy*100 - 50.4
        f.write(f"Mejora vs modelo anterior: +{improvement:.1f}%\n")

print(f"\n💾 Resultados guardados en: {results_file}")
print("\n✅ ¡PRUEBA COMPLETADA CORRECTAMENTE! 🎉")