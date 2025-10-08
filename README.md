# Detector de Emails Spam (Flask + Scikit-learn)

Aplicação web para detectar se um email é spam usando TF-IDF + Regressão Logística.

## Requisitos

- Python 3.10+
- Base de dados de emails (CSV/TSV/TXT)

## Instalação

```bash
# Clone o repositório
git clone <seu-repositorio>
cd deteccao-de-emails-spam

# Crie ambiente virtual
python -m venv .venv

# Ative o ambiente virtual
# Windows:
.venv\Scripts\activate
# Linux/Mac:
source .venv/bin/activate

# Instale dependências
pip install -r requirements.txt
```

## Preparação dos dados

1. Coloque sua base de dados de emails em uma pasta (ex: `./data/`)
2. A base deve ter colunas de texto e rótulo (spam/ham)
3. Formatos suportados: CSV, TSV, TXT

## Treinamento do modelo

### Opção 1: Script de linha de comando
```bash
python train.py --data-dir ./data --artifacts-dir artifacts
```

### Opção 2: Jupyter Notebook
```bash
jupyter notebook
```
- Abra `notebooks/train_spam_detector.ipynb`
- Ajuste `DATA_DIR` para o caminho da sua base
- Execute todas as células

## Executar a aplicação

```bash
python run.py
```

- Acesse `http://localhost:5000`
- Cole o texto do email ou anexe um arquivo `.txt`

## Explicações das previsões

O app mostra:
- **Predição**: SPAM ou NÃO SPAM
- **Probabilidade**: Percentual de confiança
- **Explicação**: Tokens que mais contribuíram para a classificação
- **Tokens relevantes**: Palavras que indicam spam (positivas) ou ham (negativas)

## Estrutura do projeto

```
├── app/                    # Código Flask
│   ├── __init__.py
│   ├── routes.py
│   └── templates/
│       └── index.html
├── notebooks/              # Notebooks de treino
├── artifacts/              # Modelos salvos (.joblib)
├── train.py               # Script de treino
├── run.py                 # Servidor Flask
└── requirements.txt       # Dependências
```

## Exemplo de uso

1. Treine o modelo com sua base de dados
2. Inicie o servidor Flask
3. Acesse a interface web
4. Cole um email suspeito ou anexe um arquivo
5. Veja a análise e explicação

## Contribuição

1. Fork o projeto
2. Crie uma branch para sua feature
3. Commit suas mudanças
4. Push para a branch
5. Abra um Pull Request
