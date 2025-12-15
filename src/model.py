# model.py - VERSIÓN CORREGIDA (sin nombres duplicados)

import tensorflow as tf
from tensorflow.keras import layers, models, applications
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

from .config import IMG_HEIGHT, IMG_WIDTH, NUM_CLASSES, LEARNING_RATE, CLASS_NAMES, GLASS_LOSS_WEIGHT, CLASS_WEIGHTS
import numpy as np


class GlassAwareLossV2(tf.keras.losses.Loss):
    """Loss personalizada MEJORADA con pesos dinámicos"""
    def __init__(self, class_weights=None, name='glass_aware_loss_v2'):
        super().__init__(name=name)
        self.class_weights = class_weights or {}
        self.glass_class_idx = CLASS_NAMES.index('glass') if 'glass' in CLASS_NAMES else 1
        self.standard_loss = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=False, reduction='none')
        
    def call(self, y_true, y_pred):
        # Pérdida base
        per_sample_loss = self.standard_loss(y_true, y_pred)
        
        # Aplicar pesos de clase
        weights = tf.ones_like(y_true, dtype=tf.float32)
        
        for class_idx, weight in self.class_weights.items():
            class_mask = tf.cast(tf.equal(y_true, class_idx), tf.float32)
            weights = weights + (weight - 1.0) * class_mask
        
        # Peso extra para vidrio
        glass_mask = tf.cast(tf.equal(y_true, self.glass_class_idx), tf.float32)
        glass_weight = GLASS_LOSS_WEIGHT
        weights = weights + (glass_weight - 1.0) * glass_mask
        
        # Pérdida ponderada
        weighted_loss = per_sample_loss * weights
        
        return tf.reduce_mean(weighted_loss)
    
    def get_config(self):
        return {
            'class_weights': self.class_weights,
            'name': self.name
        }


def build_improved_model_v3():
    """MODELO MEJORADO V3 con fine-tuning avanzado - NOMBRES ÚNICOS"""
    input_shape = (IMG_HEIGHT, IMG_WIDTH, 3)
    
    print("🧠 Construyendo modelo mejorado V3...")
    
    # 1. DATA AUGMENTATION MEJORADA
    data_augmentation = tf.keras.Sequential(
        [
            layers.RandomFlip("horizontal_and_vertical"),
            layers.RandomRotation(0.15),
            layers.RandomZoom(0.25),
            layers.RandomContrast(0.3),
            layers.RandomTranslation(0.1, 0.1),
        ],
        name="advanced_data_augmentation",
    )
    
    # 2. BASE MODEL con fine-tuning estratégico
    base_model = MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights="imagenet",
        alpha=1.0
    )
    
    # ESTRATEGIA DE FINE-TUNING
    base_model.trainable = True
    
    # Congelar primeras 100 capas
    for layer in base_model.layers[:100]:
        layer.trainable = False
    
    # Capas 100-130: training lento
    for layer in base_model.layers[100:130]:
        layer.trainable = True
    
    # Capas finales (130+): training completo
    for layer in base_model.layers[130:]:
        layer.trainable = True
    
    print(f"   Capas congeladas: 0-99")
    print(f"   Capas semi-congeladas: 100-129")
    print(f"   Capas entrenables: 130+")
    
    # 3. ARQUITECTURA MEJORADA
    inputs = layers.Input(shape=input_shape, name="input_image")
    
    # Aplicar augmentación
    x = data_augmentation(inputs)
    x = preprocess_input(x)
    
    # Pasar por base model
    x = base_model(x, training=True)
    
    # 4. MÚLTIPLES RAMAS DE CARACTERÍSTICAS
    # Rama 1: Features globales
    global_branch = layers.GlobalAveragePooling2D(name="global_avg_pool_v3")(x)
    global_branch = layers.Dense(256, activation='relu', name='global_dense_v3')(global_branch)
    global_branch = layers.Dropout(0.3, name='global_dropout_v3')(global_branch)
    
    # Rama 2: Features locales
    local_branch = layers.Conv2D(256, (3, 3), activation='relu', padding='same', name='local_conv_v3')(x)
    local_branch = layers.GlobalMaxPooling2D(name="local_max_pool_v3")(local_branch)
    local_branch = layers.Dense(128, activation='relu', name='local_dense_v3')(local_branch)
    local_branch = layers.Dropout(0.3, name='local_dropout_v3')(local_branch)
    
    # Rama 3: Features para vidrio
    glass_branch = layers.SeparableConv2D(128, (3, 3), activation='relu', padding='same', name='glass_conv1_v3')(x)
    glass_branch = layers.SeparableConv2D(64, (3, 3), activation='relu', padding='same', name='glass_conv2_v3')(glass_branch)
    glass_branch = layers.GlobalAveragePooling2D(name="glass_pool_v3")(glass_branch)
    glass_branch = layers.Dense(64, activation='relu', name='glass_dense_v3')(glass_branch)
    glass_branch = layers.Dropout(0.4, name='glass_dropout_v3')(glass_branch)
    
    # Rama 4: Features de bordes
    edge_branch = layers.Conv2D(64, (1, 1), activation='relu', name='edge_conv_v3')(x)
    edge_branch = layers.GlobalMaxPooling2D(name="edge_pool_v3")(edge_branch)
    edge_branch = layers.Dense(32, activation='relu', name='edge_dense_v3')(edge_branch)
    
    # 5. COMBINAR TODAS LAS RAMAS
    combined = layers.Concatenate(name='all_features_combined_v3')([
        global_branch, 
        local_branch, 
        glass_branch, 
        edge_branch
    ])
    
    # 6. CAPAS DE CLASIFICACIÓN CON NOMBRES ÚNICOS
    x = layers.Dense(512, activation='relu', 
                     kernel_regularizer=tf.keras.regularizers.l2(0.001),
                     name='dense_1_v3')(combined)
    x = layers.BatchNormalization(name='bn_1_v3')(x)
    x = layers.Dropout(0.5, name='dropout_1_v3')(x)  # ÚNICO
    
    x = layers.Dense(256, activation='relu',
                     kernel_regularizer=tf.keras.regularizers.l2(0.001),
                     name='dense_2_v3')(x)
    x = layers.BatchNormalization(name='bn_2_v3')(x)
    x = layers.Dropout(0.4, name='dropout_2_v3')(x)  # ÚNICO
    
    x = layers.Dense(128, activation='relu',
                     kernel_regularizer=tf.keras.regularizers.l2(0.001),
                     name='dense_3_v3')(x)
    x = layers.Dropout(0.3, name='dropout_3_v3')(x)  # ÚNICO
    
    # 7. SALIDA
    outputs = layers.Dense(NUM_CLASSES, activation="softmax", name="predictions_v3")(x)
    
    # Crear modelo
    model = models.Model(inputs, outputs, name="TrashNet_Improved_V3")
    
    # 8. COMPILACIÓN CON MÉTRICAS SIMPLIFICADAS
    optimizer = tf.keras.optimizers.Adam(
        learning_rate=LEARNING_RATE,
        weight_decay=0.0001
    )
    
    loss_fn = GlassAwareLossV2(class_weights=CLASS_WEIGHTS)
    
    # MÉTRICAS SIMPLIFICADAS (sin AUC para evitar errores)
    metrics = [
        'accuracy',
        tf.keras.metrics.Precision(name='precision'),
        tf.keras.metrics.Recall(name='recall')
        # tf.keras.metrics.AUC(name='auc', multi_label=True)  # REMOVIDO TEMPORALMENTE
    ]
    
    model.compile(
        optimizer=optimizer,
        loss=loss_fn,
        metrics=metrics
    )
    
    # 9. RESUMEN
    trainable_count = np.sum([tf.keras.backend.count_params(w) for w in model.trainable_weights])
    non_trainable_count = np.sum([tf.keras.backend.count_params(w) for w in model.non_trainable_weights])
    
    print(f"\n📊 RESUMEN DEL MODELO:")
    print(f"   Parámetros entrenables: {trainable_count:,}")
    print(f"   Parámetros no entrenables: {non_trainable_count:,}")
    print(f"   Total parámetros: {trainable_count + non_trainable_count:,}")
    print(f"   Learning Rate inicial: {LEARNING_RATE}")
    print(f"   Peso vidrio en loss: {GLASS_LOSS_WEIGHT}x")
    
    model.summary()
    return model


def build_model():
    """Función principal - devuelve el modelo mejorado"""
    return build_improved_model_v3()


# Clase para métricas específicas (opcional)
class ClassSpecificMetrics:
    @staticmethod
    def get_class_precision(class_idx):
        def precision(y_true, y_pred):
            y_pred_class = tf.argmax(y_pred, axis=-1)
            true_positives = tf.reduce_sum(
                tf.cast(tf.logical_and(
                    tf.equal(y_true, class_idx),
                    tf.equal(y_pred_class, class_idx)
                ), tf.float32)
            )
            predicted_positives = tf.reduce_sum(
                tf.cast(tf.equal(y_pred_class, class_idx), tf.float32)
            )
            return true_positives / (predicted_positives + tf.keras.backend.epsilon())
        return precision
    
    @staticmethod
    def get_class_recall(class_idx):
        def recall(y_true, y_pred):
            y_pred_class = tf.argmax(y_pred, axis=-1)
            true_positives = tf.reduce_sum(
                tf.cast(tf.logical_and(
                    tf.equal(y_true, class_idx),
                    tf.equal(y_pred_class, class_idx)
                ), tf.float32)
            )
            actual_positives = tf.reduce_sum(
                tf.cast(tf.equal(y_true, class_idx), tf.float32)
            )
            return true_positives / (actual_positives + tf.keras.backend.epsilon())
        return recall