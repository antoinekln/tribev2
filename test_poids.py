import torch
import yaml
from pathlib import Path
from tribev2.demo_utils import TribeModel

# Chemins locaux
model_dir = Path("./tribev2_huggingface")
ckpt_path = model_dir / "best.ckpt"
config_path = model_dir / "config.yaml"

print(f"🔍 Vérification des fichiers dans {model_dir}...")

if ckpt_path.exists() and config_path.exists():
    print("✅ Fichiers trouvés. Tentative de chargement du modèle TRIBE v2...")
    try:
        # On charge le modèle en utilisant le dossier local au lieu du repo distant
        model = TribeModel.from_pretrained(model_dir, checkpoint_name="best.ckpt")
        print("\n🚀 SUCCÈS ! Le modèle a été chargé correctement depuis ton dossier local.")
        print(f"Appareil utilisé : {model.device}")
        
    except Exception as e:
        print(f"\n❌ Erreur lors du chargement : {e}")
else:
    print("❌ Fichiers manquants dans le dossier tribev2_huggingface.")
