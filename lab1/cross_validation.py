import numpy as np
from sklearn.base import clone


def k_fold(X, k=5, shuffle=True, random_state=42):
    if not 2 <= k <= len(X):
        raise ValueError("k должно быть между двумя и количеством объектов")
    
    indices = np.arange(len(X))
    if shuffle:
        np.random.RandomState(random_state).shuffle(indices)
    
    for test in np.array_split(indices, k):
        train = np.setdiff1d(np.arange(len(X)), test)
        yield train, np.sort(test)


def leave_one_out(X):
    if len(X) < 2:
        raise ValueError("Требуется хотя бы два объекта в выборке")
    
    indices = np.arange(len(X))
    for i in indices:
        yield indices[indices != i], np.array([i])


def cross_val_mse(model, X, y, splits):
    if not hasattr(X, "iloc"):
        X = np.asarray(X)
    
    y = np.asarray(y, dtype=float).reshape(-1)
    scores = []
    for train, test in splits:
        X_train = X.iloc[train] if hasattr(X, "iloc") else X[train]
        X_test = X.iloc[test] if hasattr(X, "iloc") else X[test]
        
        cur = clone(model)
        cur.fit(X_train, y[train])
        pred = cur.predict(X_test)
        scores.append(np.mean((y[test] - pred) ** 2))

    return np.array(scores)
