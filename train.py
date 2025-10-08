import argparse
from pathlib import Path
import sys
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
import joblib


def load_dataset(root: Path) -> pd.DataFrame:
    files = list(root.glob('**/*.csv')) + list(root.glob('**/*.tsv')) + list(root.glob('**/*.txt'))
    if not files:
        raise FileNotFoundError(f'Nenhum arquivo CSV/TSV/TXT encontrado em {root}')
    for f in files:
        try:
            if f.suffix.lower() == '.tsv':
                df = pd.read_csv(f, sep='\t', encoding='utf-8', engine='python')
            elif f.suffix.lower() == '.txt':
                try:
                    df = pd.read_csv(f, sep='\t', encoding='utf-8', engine='python')
                except Exception:
                    df = pd.read_csv(f, encoding='utf-8', engine='python')
            else:
                df = pd.read_csv(f, encoding='utf-8', engine='python')
            if len(df) > 0:
                print(f'Usando arquivo: {f}')
                return df
        except Exception as e:
            print(f'Falha ao ler {f}: {e}')
    raise RuntimeError('Falha ao carregar qualquer arquivo no diretório')


def pick_column(candidates, df: pd.DataFrame) -> str:
    for c in candidates:
        if c in df.columns:
            return c
    for c in df.columns:
        if df[c].dtype == 'object':
            return c
    return df.columns[0]


def normalize_label(val):
    if isinstance(val, str):
        v = val.strip().lower()
        if v in ['spam','1','true','yes','y','sim']:
            return 1
        if v in ['ham','0','false','no','n','nao','não']:
            return 0
        return None
    if isinstance(val, (int, np.integer)):
        return 1 if int(val) == 1 else 0
    if isinstance(val, bool):
        return 1 if val else 0
    return None


def main():
    parser = argparse.ArgumentParser(description='Treinar detector de spam (TF-IDF + LogisticRegression).')
    parser.add_argument('--data-dir', required=True, help='Diretório com a base de emails (CSV/TSV/TXT). Exemplo: ./data')
    parser.add_argument('--artifacts-dir', default='artifacts', help='Diretório para salvar artefatos.')
    parser.add_argument('--max-features', type=int, default=50000)
    parser.add_argument('--min-df', type=int, default=2)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    artifacts_dir = Path(args.artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    print('Carregando dataset...')
    df = load_dataset(data_dir)

    text_candidates = ['text','message','email','Email Text','content','Body','v2']
    label_candidates = ['label','spam','is_spam','target','v1']

    text_col = pick_column(text_candidates, df)
    label_col = pick_column(label_candidates, df)
    print(f'Coluna de texto: {text_col} | Coluna rótulo: {label_col}')

    X_raw = df[text_col].astype(str).fillna('')
    y_raw = df[label_col]

    y = y_raw.map(normalize_label)
    mask = y.notna()
    X_raw = X_raw[mask]
    y = y[mask].astype(int)
    print(f'Amostras após limpeza: {len(y)}')
    if len(y) < 20:
        print('Poucas amostras após limpeza; verifique as colunas e rótulos.')

    print('Split e vetorização...')
    X_train, X_test, y_train, y_test = train_test_split(X_raw, y, test_size=0.2, random_state=42, stratify=y)

    vectorizer = TfidfVectorizer(ngram_range=(1,2), min_df=args.min_df, max_features=args.max_features)
    Xtr = vectorizer.fit_transform(X_train)
    Xte = vectorizer.transform(X_test)

    print('Treinando modelo...')
    clf = LogisticRegression(max_iter=200, solver='liblinear')
    clf.fit(Xtr, y_train)

    print('Métricas de teste:')
    print(classification_report(y_test, clf.predict(Xte)))

    print('Salvando artefatos...')
    joblib.dump(vectorizer, artifacts_dir / 'tfidf_vectorizer.joblib')
    joblib.dump(clf, artifacts_dir / 'model_logreg.joblib')
    print(f'OK. Artefatos em: {artifacts_dir.resolve()}')


if __name__ == '__main__':
    sys.exit(main())
