import numpy as np

try:
    from preproc import load_data, evaluate, cross_val_accuracy
except ImportError:
    from hw3.preproc import load_data, evaluate, cross_val_accuracy


# QDA (solução fechada, covariância própria por classe)
def qda_fit(X, y, reg=0.0):
    model = []
    for c in [0, 1]:
        Xc = X[y == c]
        cov = (1 - reg) * np.cov(Xc.T) + reg * np.eye(X.shape[1])   # regularização
        model.append((Xc.mean(axis=0), np.linalg.inv(cov), np.linalg.slogdet(cov)[1], np.mean(y == c)))
    return model


def qda_predict(model, X):
    scores = []
    for mean, inv_cov, logdet, prior in model:
        d = X - mean
        scores.append(-0.5 * logdet - 0.5 * np.sum(d @ inv_cov * d, axis=1) + np.log(prior))
    return np.column_stack(scores).argmax(axis=1)


# k-NN (distância euclidiana, voto majoritário)
def knn_predict(model, X, k):
    X_tr, y_tr = model
    # distância euclidiana ao quadrado entre cada ponto de X e cada ponto do treino
    d = (X ** 2).sum(1)[:, None] + (X_tr ** 2).sum(1)[None, :] - 2 * X @ X_tr.T
    nearest = np.argsort(d, axis=1)[:, :k]
    return (y_tr[nearest].mean(axis=1) > 0.5).astype(int)


def run_nonlinear():
    """Q2: classificação não linear (QDA e k-NN), com hiperparâmetros escolhidos por CV 5-fold."""
    X_train, X_test, y_train, y_test, _ = load_data()
    results = {}

    # QDA: escolhe a regularização por CV
    regs = [0.0, 0.01, 0.05, 0.1, 0.2, 0.3, 0.5]
    cv = [cross_val_accuracy(lambda X, y, r=r: qda_fit(X, y, r), qda_predict, X_train, y_train) for r in regs]
    best_reg = regs[int(np.argmax(cv))]
    print(f"QDA - reg escolhido por CV: {best_reg} | acc CV = {max(cv):.4f}")
    evaluate("QDA", y_test, qda_predict(qda_fit(X_train, y_train, best_reg), X_test), results)

    # k-NN: escolhe k por CV
    ks = list(range(1, 32, 2))
    cv = [cross_val_accuracy(lambda X, y: (X, y), lambda m, X, k=k: knn_predict(m, X, k), X_train, y_train)
          for k in ks]
    best_k = ks[int(np.argmax(cv))]
    print(f"\nk-NN - k escolhido por CV: {best_k} | acc CV = {max(cv):.4f}")
    evaluate("k-NN", y_test, knn_predict((X_train, y_train), X_test, best_k), results)
    return results


if __name__ == '__main__':
    print("=" * 60)
    print("Q2: MODELOS NÃO LINEARES")
    print("=" * 60)
    run_nonlinear()
