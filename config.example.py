# Configurações de exemplo para o projeto
# Copie este arquivo para config.py e ajuste conforme necessário

import os
from pathlib import Path

# Diretórios
BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
DATA_DIR = BASE_DIR / "data"  # Coloque sua base de dados aqui

# Configurações do Flask
FLASK_CONFIG = {
    'DEBUG': True,
    'SECRET_KEY': 'sua-chave-secreta-aqui',  # Gere uma chave segura
    'HOST': '0.0.0.0',
    'PORT': 5000
}

# Configurações do modelo
MODEL_CONFIG = {
    'max_features': 50000,
    'min_df': 2,
    'ngram_range': (1, 2),
    'max_iter': 200,
    'solver': 'liblinear'
}

# Configurações de upload
UPLOAD_CONFIG = {
    'max_content_length': 16 * 1024 * 1024,  # 16MB
    'allowed_extensions': {'txt', 'csv', 'tsv'}
}
