import os
import random
from typing import List, Tuple

import tensorflow as tf
import tensorflow_addons as tfa  # Para augmentación avanzada

from .config import DATA_DIR, CLASS_NAMES, IMG_HEIGHT, IMG_WIDTH, BATCH_SIZE

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)


def _get_filepaths_and_labels(
    data_dir: str,
    class_names: List[str],
) -> Tuple[List[str], List[int]]:
    filepaths = []
    labels = []

    missing_dirs = [cls for cls in class_names if not os.path.isdir(os.path.join(data_dir, cls))]
    if missing_dirs:
        raise FileNotFoundError(
            f"Faltan carpetas de clase en {data_dir}: {', '.join(missing_dirs)}"
        )

    for idx, class_name in enumerate(class_names):
        class_dir = os.path.join(data_dir, class_name)

        for fname in os.listdir(class_dir):
            if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                filepaths.append(os.path.join(class_dir, fname))
                labels.append(idx)

    if not filepaths:
        raise ValueError(f"No se encontraron imágenes en {data_dir}")

    combined = list(zip(filepaths, labels))
    random.shuffle(combined)
    filepaths, labels = zip(*combined)

    return list(filepaths), list(labels)


def _apply_advanced_augmentation(image):
    """AUGMENTACIÓN AVANZADA PARA TODAS LAS CLASES"""
    # Aplicar múltiples transformaciones secuenciales
    
    # 1. FLIPS aleatorios (horizontal y vertical)
    if tf.random.uniform(()) > 0.3:
        image = tf.image.random_flip_left_right(image)
    if tf.random.uniform(()) > 0.7:
        image = tf.image.random_flip_up_down(image)
    
    # 2. ROTACIÓN (±30 grados)
    image = tfa.image.rotate(image, 
        tf.random.uniform([], -0.52, 0.52),  # ±30° en radianes
        interpolation='BILINEAR'
    )
    
    # 3. ZOOM y CROP aleatorio
    if tf.random.uniform(()) > 0.4:
        # Zoom aleatorio
        scale = tf.random.uniform([], 0.8, 1.2)
        new_height = tf.cast(IMG_HEIGHT * scale, tf.int32)
        new_width = tf.cast(IMG_WIDTH * scale, tf.int32)
        
        # Redimensionar
        image = tf.image.resize(image, [new_height, new_width])
        
        # Crop aleatorio al tamaño original
        image = tf.image.random_crop(image, size=[IMG_HEIGHT, IMG_WIDTH, 3])
    
    # 4. TRANSFORMACIONES DE COLOR MÁS FUERTES
    # Brillo (más variación)
    image = tf.image.random_brightness(image, max_delta=0.35)
    
    # Contraste (más rango)
    image = tf.image.random_contrast(image, lower=0.6, upper=1.4)
    
    # Saturación
    image = tf.image.random_saturation(image, lower=0.7, upper=1.3)
    
    # Matiz (Hue)
    image = tf.image.random_hue(image, max_delta=0.08)
    
    # 5. DISTORSIÓN PERSPECTIVA (para simular diferentes ángulos)
    if tf.random.uniform(()) > 0.6:
        try:
            image = tfa.image.transform(
                image,
                tf.random.normal([8], mean=0.0, stddev=0.02),
                interpolation='BILINEAR'
            )
        except:
            pass  # Si falla, continuar sin esta transformación
    
    # 6. RUIDO GAUSSIANO (para robustez)
    if tf.random.uniform(()) > 0.5:
        noise = tf.random.normal(tf.shape(image), mean=0.0, stddev=0.02)
        image = image + noise
        image = tf.clip_by_value(image, 0.0, 1.0)
    
    # 7. BLUR aleatorio (para simular movimiento/desenfoque)
    if tf.random.uniform(()) > 0.7:
        image = tfa.image.gaussian_filter2d(image, filter_shape=3, sigma=0.5)
    
    # 8. CORTE aleatorio (CutOut/CutMix simplificado)
    if tf.random.uniform(()) > 0.6:
        mask_height = tf.random.uniform([], 0.1, 0.3) * IMG_HEIGHT
        mask_width = tf.random.uniform([], 0.1, 0.3) * IMG_WIDTH
        mask_height = tf.cast(mask_height, tf.int32)
        mask_width = tf.cast(mask_width, tf.int32)
        
        y = tf.random.uniform([], 0, IMG_HEIGHT - mask_height, dtype=tf.int32)
        x = tf.random.uniform([], 0, IMG_WIDTH - mask_width, dtype=tf.int32)
        
        # Crear máscara de ceros para la región
        zeros = tf.zeros([mask_height, mask_width, 3])
        
        # Actualizar la región
        indices = tf.reshape(tf.range(IMG_HEIGHT * IMG_WIDTH), (IMG_HEIGHT, IMG_WIDTH))
        mask = tf.logical_and(
            tf.greater_equal(indices, y * IMG_WIDTH + x),
            tf.less(indices, (y + mask_height) * IMG_WIDTH + (x + mask_width))
        )
        mask = tf.expand_dims(mask, -1)
        mask = tf.tile(mask, [1, 1, 3])
        
        image = tf.where(mask, zeros, image)
    
    return image


def _apply_glass_specific_augmentation(image):
    """AUGMENTACIÓN SUPER ESPECÍFICA PARA VIDRIO"""
    # 1. BRILLO EXTREMO (vidrio refleja mucho)
    image = tf.image.random_brightness(image, max_delta=0.5)
    
    # 2. CONTRASTE VARIABLE (de transparente a opaco)
    image = tf.image.random_contrast(image, lower=0.5, upper=1.5)
    
    # 3. TONO AZUL/VERDE (característico de vidrio)
    if tf.random.uniform(()) > 0.4:
        r, g, b = tf.split(image, 3, axis=-1)
        # Aumentar azul y verde, reducir rojo
        b = b * tf.random.uniform([], 1.0, 1.6)
        g = g * tf.random.uniform([], 1.0, 1.4)
        r = r * tf.random.uniform([], 0.7, 1.1)
        image = tf.concat([r, g, b], axis=-1)
    
    # 4. REFLEJOS SIMULADOS (highlights)
    if tf.random.uniform(()) > 0.6:
        # Crear máscara de reflejos
        highlight_mask = tf.random.uniform([IMG_HEIGHT, IMG_WIDTH, 3], 0.0, 1.0)
        highlight_mask = tf.cast(highlight_mask > 0.8, tf.float32)
        
        # Añadir brillo en áreas específicas
        highlight_strength = tf.random.uniform([], 0.3, 0.7)
        image = image + highlight_mask * highlight_strength
        image = tf.clip_by_value(image, 0.0, 1.0)
    
    # 5. DISTORSIÓN DE REFRACCIÓN (para vidrio curvo)
    if tf.random.uniform(()) > 0.7:
        try:
            # Distorsión de onda para simular vidrio
            image = tfa.image.transform(
                image,
                tf.random.normal([8], mean=0.0, stddev=0.03),
                interpolation='BILINEAR'
            )
        except:
            pass
    
    # 6. SIMULAR TRANSPARENCIA (mezcla con fondo)
    if tf.random.uniform(()) > 0.5:
        alpha = tf.random.uniform([], 0.8, 1.0)  # Opacidad
        # Crear fondo aleatorio
        background = tf.random.uniform([IMG_HEIGHT, IMG_WIDTH, 3], 0.0, 1.0)
        image = alpha * image + (1 - alpha) * background
    
    # 7. SOMBRAS/OCLUSIONES (para vidrio parcialmente cubierto)
    if tf.random.uniform(()) > 0.6:
        shadow_mask = tf.random.uniform([IMG_HEIGHT, IMG_WIDTH, 1], 0.0, 1.0)
        shadow_mask = tf.tile(shadow_mask, [1, 1, 3])
        shadow_strength = tf.random.uniform([], 0.3, 0.7)
        image = image * (1 - shadow_mask * shadow_strength)
    
    return image


def _preprocess_image(path: tf.Tensor, label: tf.Tensor, training: bool = False):
    """Preprocesamiento con augmentación mejorada"""
    # Leer y decodificar imagen
    image = tf.io.read_file(path)
    image = tf.image.decode_image(image, channels=3, expand_animations=False)
    image.set_shape((None, None, 3))
    
    # Redimensionar
    image = tf.image.resize(image, [IMG_HEIGHT, IMG_WIDTH])
    
    # Convertir a float32 y normalizar a [0, 1]
    image = tf.cast(image, tf.float32) / 255.0
    
    # Aplicar augmentación si está en modo entrenamiento
    if training:
        # Índice del vidrio
        glass_idx = CLASS_NAMES.index('glass') if 'glass' in CLASS_NAMES else 1
        
        # Aumentación avanzada para todas las clases
        image = _apply_advanced_augmentation(image)
        
        # Aumentación ESPECIAL solo para vidrio
        if tf.equal(label, glass_idx):
            image = _apply_glass_specific_augmentation(image)
    
    # Asegurar que los valores estén en [0, 1]
    image = tf.clip_by_value(image, 0.0, 1.0)
    
    # Aplicar normalización específica para MobileNetV2
    # Media y desviación estándar de ImageNet
    image = (image - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    
    return image, label


def _configure_dataset(ds: tf.data.Dataset, training: bool = False):
    """Configura dataset con optimizaciones"""
    AUTOTUNE = tf.data.AUTOTUNE
    
    # Mapear preprocesamiento (con o sin aumentación)
    ds = ds.map(
        lambda path, label: _preprocess_image(path, label, training),
        num_parallel_calls=AUTOTUNE
    )
    
    # Optimizaciones
    if training:
        ds = ds.shuffle(2000, seed=RANDOM_SEED, reshuffle_each_iteration=True)
    
    ds = ds.batch(BATCH_SIZE)
    ds = ds.cache()
    ds = ds.prefetch(AUTOTUNE)
    
    return ds


def create_datasets(
    train_split: float = 0.7,
    val_split: float = 0.2,
):
    """Crea datasets de entrenamiento, validación y test"""
    filepaths, labels = _get_filepaths_and_labels(DATA_DIR, CLASS_NAMES)
    total = len(filepaths)
    
    if total == 0:
        raise ValueError(f"No se encontraron imágenes en {DATA_DIR}")
    
    # Calcular splits
    train_end = int(total * train_split)
    val_end = train_end + int(total * val_split)

    # Dividir datos
    train_paths = filepaths[0:train_end]
    train_labels = labels[0:train_end]

    val_paths = filepaths[train_end:val_end]
    val_labels = labels[train_end:val_end]

    test_paths = filepaths[val_end:]
    test_labels = labels[val_end:]

    # Crear datasets
    train_ds = tf.data.Dataset.from_tensor_slices((train_paths, train_labels))
    val_ds = tf.data.Dataset.from_tensor_slices((val_paths, val_labels))
    test_ds = tf.data.Dataset.from_tensor_slices((test_paths, test_labels))

    # Configurar datasets
    train_ds = _configure_dataset(train_ds, training=True)
    val_ds = _configure_dataset(val_ds, training=False)
    test_ds = _configure_dataset(test_ds, training=False)

    # Estadísticas DETALLADAS
    print(f"\n📊 DISTRIBUCIÓN DEL DATASET:")
    print(f"   Total imágenes: {total}")
    print(f"   Entrenamiento: {len(train_paths)} ({train_split*100:.0f}%)")
    print(f"   Validación: {len(val_paths)} ({val_split*100:.0f}%)")
    print(f"   Test: {len(test_paths)} ({100-train_split*100-val_split*100:.0f}%)")
    
    # Distribución por clase CON PESOS
    print(f"\n📈 DISTRIBUCIÓN POR CLASE (con pesos):")
    from .config import CLASS_WEIGHTS
    for idx, class_name in enumerate(CLASS_NAMES):
        train_count = train_labels.count(idx)
        val_count = val_labels.count(idx)
        test_count = test_labels.count(idx)
        total_class = train_count + val_count + test_count
        weight = CLASS_WEIGHTS.get(idx, 1.0)
        print(f"   {class_name:10s}: {total_class:4d} total "
              f"({train_count:3d}/{val_count:3d}/{test_count:3d}) "
              f"Peso: {weight:.2f}x")

    return train_ds, val_ds, test_ds


def get_class_distribution():
    """Obtiene distribución completa por clase"""
    filepaths, labels = _get_filepaths_and_labels(DATA_DIR, CLASS_NAMES)
    
    distribution = {class_name: 0 for class_name in CLASS_NAMES}
    for label in labels:
        distribution[CLASS_NAMES[label]] += 1
    
    return distribution


# Función para preprocesar una sola imagen en inferencia
def preprocess_single_image(image_bytes):
    """Preprocesa una imagen para inferencia"""
    # Decodificar
    image = tf.image.decode_image(image_bytes, channels=3, expand_animations=False)
    image.set_shape((None, None, 3))
    
    # Redimensionar manteniendo aspecto (con padding si es necesario)
    image = tf.image.resize_with_pad(image, IMG_HEIGHT, IMG_WIDTH)
    
    # Normalizar
    image = tf.cast(image, tf.float32) / 255.0
    image = (image - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    
    # Añadir dimensión de batch
    image = tf.expand_dims(image, axis=0)
    
    return image