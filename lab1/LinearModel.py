import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin


class MyLinearRegression(RegressorMixin, BaseEstimator):
    ANALYTICAL, GD, SGD = "analytical", "gd", "sgd"

    def __init__(self, method=ANALYTICAL, step=0.01, iters=2000, random_state=42,
                 batch_size=1):
        self.method = method
        self.step = step
        self.iters = iters
        self.random_state = random_state
        self.batch_size = batch_size

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        self.n_features_in_ = X.shape[1]
        y = np.asarray(y, dtype=float).reshape(-1)
        X = np.column_stack((np.ones(len(X)), X))
        w = np.zeros(X.shape[1])

        if self.method == self.ANALYTICAL:
            w = np.linalg.pinv(X.T @ X) @ X.T @ y
            
        elif self.method == self.GD:
            first = X.T @ X / len(X)
            second = X.T @ y / len(X)
            
            for i in range(self.iters):
                w -= self.step * (first @ w - second)
            
        elif self.method == self.SGD:
            rng = np.random.default_rng(self.random_state)
            for t in range(1, self.iters + 1):
                indices = rng.integers(len(X), size=self.batch_size)
                X_batch = X[indices]
                errors = X_batch @ w - y[indices]
                gradient = X_batch.T @ errors / self.batch_size
                rate = self.step / t ** 0.75
                w -= rate * gradient
        else:
            raise ValueError("метод должен быть analytical, gd или sgd")

        self.b = w[0]
        self.w = w[1:]
        
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        return X @ self.w + self.b


class MyRegularizedLinearRegression(MyLinearRegression):
    L1, L2, ELASTIC_NET, LP = 'l1', 'l2', 'elasticnet', 'lp'
    
    def __init__(self, reg_type=L2, alpha=0.1, l1_ratio=0.5, p=3,
                 step=0.1, iters=100000):
        self.reg_type = reg_type
        self.alpha = alpha
        self.l1_ratio = l1_ratio
        self.p = p
        self.step = step
        self.iters = iters

    def _reg_gradient(self, w):
        if self.reg_type == self.L1:
            return np.sign(w)
        if self.reg_type == self.L2:
            return 2 * w
        if self.reg_type == self.ELASTIC_NET:
            return self.l1_ratio * np.sign(w) + (1 - self.l1_ratio) * w
        
        gradient = np.zeros_like(w)
        nonzero = w != 0
        gradient[nonzero] = (self.p * np.sign(w[nonzero]) * np.abs(w[nonzero]) ** (self.p - 1))
        return gradient

    def fit(self, X, y):
        if self.reg_type not in ("l1", "l2", "elasticnet", "lp"):
            raise ValueError("Тип регуляризации должен быть l1, l2, elasticnet или lp")
        
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1)
        self.n_features_in_ = X.shape[1]
        X = np.column_stack((np.ones(len(X)), X))
        
        first = X.T @ X
        second = X.T @ y
        w = np.linalg.pinv(first) @ second
        
        for i in range(self.iters):
            grad = 2 * (first @ w - second)
            grad[1:] += self.alpha * self._reg_gradient(w[1:])
            rate = self.step / (2 * len(X))
            if (self.reg_type in (self.L1, self.ELASTIC_NET)
                    or (self.reg_type == self.LP and self.p == 1)):
                rate /= (1 + i / 1000) ** 0.75
            w -= rate * grad
        
        self.b = w[0]
        self.w = w[1:]
        return self
