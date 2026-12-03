import numpy as np

try:
    from preproc import load_data, evaluate
except ImportError:
    from hw3.preproc import load_data, evaluate


# LDA (solução fechada)
def lda_fit(X, y):
    classes = [0, 1]
    means = np.array([X[y == c].mean(axis=0) for c in classes])
    priors = np.array([np.mean(y == c) for c in classes])
    # covariância comum (agrupada) entre as classes
    cov = sum(np.cov(X[y == c].T) * (np.sum(y == c) - 1) for c in classes) / (len(y) - 2)
    return means, priors, np.linalg.inv(cov)


def lda_predict(model, X):
    means, priors, inv_cov = model
    # função discriminante: x' S^-1 mu_k - 0.5 mu_k' S^-1 mu_k + log(pi_k)
    scores = np.column_stack([X @ inv_cov @ m - 0.5 * m @ inv_cov @ m + np.log(p)
                              for m, p in zip(means, priors)])
    return scores.argmax(axis=1)


def run_linear():
    """Q1: classificação linear (LDA) com todos os 11 preditores."""
    X_train, X_test, y_train, y_test, _ = load_data()
    results = {}

    lda = lda_fit(X_train, y_train)
    evaluate("LDA", y_test, lda_predict(lda, X_test), results)
    return results


if __name__ == '__main__':
    print("=" * 60)
    print("Q1: MODELO LINEAR - LDA (todos os preditores)")
    print("=" * 60)
    run_linear()
