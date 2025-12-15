import os

# Carpeta base del proyecto (la que contiene src, data, models)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Ruta al dataset (carpetas por clase dentro de data/trashnet)
DATA_DIR = os.path.join(BASE_DIR, "data", "trashnet")

# Carpeta donde se guardará el modelo entrenado
MODEL_DIR = os.path.join(BASE_DIR, "models")

# Parámetros de imágenes
IMG_HEIGHT = 224
IMG_WIDTH = 224
IMG_SIZE = (IMG_HEIGHT, IMG_WIDTH)
BATCH_SIZE = 32

# Clases del dataset (subcarpetas en data/trashnet/)
CLASS_NAMES = [
    "cardboard",
    "glass",
    "metal",
    "paper",
    "plastic",
    "trash",
]

NUM_CLASSES = len(CLASS_NAMES)

# ==================== PESOS DE CLASE MEJORADOS ====================
# Basado en distribución: cardboard:403, glass:501, metal:410, paper:594, plastic:482, trash:137
CLASS_WEIGHTS = {
    0: 1.05,   # cardboard: 403
    1: 0.85,   # glass: 501 (muchas muestras, menos peso)
    2: 1.08,   # metal: 410 
    3: 0.70,   # paper: 594 (muchísimas, menos peso)
    4: 0.90,   # plastic: 482
    5: 3.50    # trash: 137 (MUY POCAS, MUCHO PESO)
}

# Peso específico para la pérdida de vidrio
GLASS_LOSS_WEIGHT = 2.8

# Parámetros de entrenamiento MEJORADOS
EPOCHS = 100           # Más épocas para fine-tuning
LEARNING_RATE = 0.0001 # Tasa inicial
PATIENCE = 15          # Más paciencia para early stopping
MIN_DELTA = 0.001      # Cambio mínimo para considerar mejora

# Nombre de archivo del modelo y mapeo de clases
MODEL_FILENAME = "trashnet_improved_v3.h5"
CLASS_MAPPING_FILENAME = "class_mapping.json"

# Para TensorBoard
LOG_DIR = os.path.join(MODEL_DIR, "logs")