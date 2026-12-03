import os
import importlib.util
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, accuracy_score, recall_score, precision_score

# Reaproveita o pré-processamento do HW2 (log1p + StandardScaler), carregando-o pelo caminho
# para não haver conflito de nome com este próprio arquivo (preproc.py).
_hw2_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'hw2', 'preproc.py')
_spec = importlib.util.spec_from_file_location('hw2_preproc', _hw2_path)
_hw2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_hw2)

SEED = 42
LABELS = ['Ruim/Médio (<7)', 'Bom (>=7)']


def load_data(test_size=0.2, random_state=SEED, threshold=7):
    """Carrega o dataset do HW2 e binariza o desfecho: 1 ('Bom') se quality >= threshold, senão 0.
    Retorna X_train, X_test (numpy), y_train, y_test (numpy 0/1) e os nomes dos preditores."""
    X_train, X_test, _, _, y_train, y_test, _, _ = _hw2.load_and_preprocess_data(
        pca_variance=None, test_size=test_size, random_state=random_state)
    return (X_train.to_numpy(), X_test.to_numpy(),
            (y_train >= threshold).astype(int).to_numpy(),
            (y_test >= threshold).astype(int).to_numpy(),
            list(X_train.columns))


# Métricas (sklearn)
def evaluate(name, y_true, y_pred, results):
    """Imprime a matriz de confusão e as métricas; guarda em `results`."""
    cm = confusion_matrix(y_true, y_pred)          # linhas = real, colunas = previsto
    tn, fp, fn, tp = cm.ravel()
    results[name] = dict(cm=cm,
                         acc=accuracy_score(y_true, y_pred),
                         sens=recall_score(y_true, y_pred),                  # recall da classe 'Bom'
                         spec=recall_score(y_true, y_pred, pos_label=0),     # recall da classe 'Ruim/Médio'
                         prec=precision_score(y_true, y_pred, zero_division=0))
    r = results[name]
    print(f"\n--- {name} ---")
    print("Matriz de confusão (linhas = real, colunas = previsto):")
    print(pd.DataFrame(cm, index=[f"Real {l}" for l in LABELS], columns=[f"Prev {l}" for l in LABELS]))
    print(f"Fração de acertos (acurácia): {r['acc']:.4f}")
    print(f"Sensibilidade (recall 'Bom'): {r['sens']:.4f} | Especificidade: {r['spec']:.4f} | Precisão 'Bom': {r['prec']:.4f}")
    print(f"Falsos positivos (Ruim previsto Bom): {fp} | Falsos negativos (Bom previsto Ruim): {fn}")


# Validação cruzada (do zero)
def cross_val_accuracy(fit, predict, X, y, k=5, seed=SEED):
    """Acurácia média em k-fold. `fit(X, y)` devolve o modelo; `predict(modelo, X)` devolve as classes."""
    idx = np.random.RandomState(seed).permutation(len(y))
    folds = np.array_split(idx, k)
    accs = []
    for i in range(k):
        val = folds[i]
        tr = np.concatenate([folds[j] for j in range(k) if j != i])
        model = fit(X[tr], y[tr])
        accs.append(np.mean(predict(model, X[val]) == y[val]))
    return np.mean(accs)


if __name__ == '__main__':
    X_train, X_test, y_train, y_test, names = load_data()
    print("=" * 60)
    print("DESCRIÇÃO DO DATASET (HW3)")
    print("=" * 60)
    print(f"Observações totais : {len(X_train) + len(X_test)} (treino={len(X_train)}, teste={len(X_test)})")
    print(f"Nº de preditores   : {X_train.shape[1]}")
    print(f"Preditores         : {names}")
    print("Desfecho           : quality binarizada (1 se quality >= 7, senão 0)")
    print(f"Proporção 'Bom' treino/teste: {y_train.mean():.3f} / {y_test.mean():.3f}")
    print(f"Classificador trivial (sempre 'Ruim/Médio') acerta: {1 - y_test.mean():.4f} no teste")
