# setup_kaggle_final.py
import json
import os

print("🎯 CONFIGURACIÓN FINAL DE KAGGLE")
print("=" * 50)

# Tus credenciales (REEMPLAZA ESTO)
YOUR_USERNAME = "Daza Albornoz Jhosias"  # ⬅️ CAMBIA ESTO
YOUR_API_KEY = "KGAT_372ba9c6606327c25d8d7d20202534d0"  # ⬅️ Y ESTO

print(f"\n📝 Usando:")
print(f"   Username: {YOUR_USERNAME}")
print(f"   API Key: {YOUR_API_KEY[:10]}...")  # Muestra solo primeros 10 chars

# Crear carpeta .kaggle
kaggle_dir = os.path.join(os.path.expanduser("~"), ".kaggle")
os.makedirs(kaggle_dir, exist_ok=True)

# Crear archivo
kaggle_data = {
    "username": YOUR_USERNAME,
    "key": YOUR_API_KEY
}

kaggle_path = os.path.join(kaggle_dir, "kaggle.json")
with open(kaggle_path, "w") as f:
    json.dump(kaggle_data, f, indent=2)

print(f"\n✅ kaggle.json creado en: {kaggle_path}")

# Establecer permisos seguros (solo lectura para el usuario)
try:
    os.chmod(kaggle_path, 0o600)  # Solo el dueño puede leer/escribir
    print("🔒 Permisos configurados correctamente")
except:
    pass

# Probar
print("\n🔍 Probando conexión...")
try:
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()
    print("🎉 ¡Autenticación exitosa!")
    
    # Buscar el dataset
    print("\n🔎 Buscando Waste Classification dataset...")
    search = api.dataset_list(search="waste-classification")
    
    if search:
        for ds in search[:2]:
            print(f"   📦 {ds.ref}")
            print(f"      Título: {ds.title}")
            print(f"      Tamaño: {ds.size}")
    else:
        print("   No se encontraron datasets")
        
except ImportError:
    print("⚠️  Kaggle API no está disponible")
except Exception as e:
    print(f"❌ Error: {str(e)[:100]}...")
    print("\n💡 Posibles problemas:")
    print("   1. API Key incompleta (debe tener 32+ caracteres)")
    print("   2. Username incorrecto")
    print("   3. API Key expirada (crea una nueva)")

print("\n🚀 COMANDO PARA DESCARGAR:")
print("   kaggle datasets download -d techsash/waste-classification-data -p datasets/")