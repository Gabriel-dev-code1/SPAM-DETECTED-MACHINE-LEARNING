# Notebooks de Treinamento

Este diretório contém notebooks Jupyter para treinamento e análise do modelo.

## Como usar

1. Coloque sua base de dados de emails em `../data/`
2. Abra o Jupyter Notebook:
   ```bash
   jupyter notebook
   ```
3. Crie um novo notebook ou use o script `../train.py` diretamente

## Exemplo de notebook

```python
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
import joblib

# Carregar dados
df = pd.read_csv('../data/spam_dataset.csv')

# Preparar dados
X = df['text']
y = df['label'].map({'spam': 1, 'ham': 0})

# Treinar modelo
vectorizer = TfidfVectorizer()
X_vec = vectorizer.fit_transform(X)

model = LogisticRegression()
model.fit(X_vec, y)

# Salvar artefatos
joblib.dump(vectorizer, '../artifacts/vectorizer.joblib')
joblib.dump(model, '../artifacts/model.joblib')
```
