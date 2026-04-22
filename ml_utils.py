"""ML utils — pure numpy CART + Random Forest + Gradient Boosting (Poisson & Gamma).

Optimisé pour design matrix binaire (one-hot dummies) : les splits ne testent que
X[:,j] > 0.5. Split-finding vectorisé via produit matriciel X.T @ (w*y).
"""
import numpy as np


# =====================================================================
# CART regression tree — weighted MSE, binary features
# =====================================================================
class DTNode:
    __slots__ = ("feature", "left", "right", "value", "is_leaf")
    def __init__(self, value):
        self.feature = -1
        self.left = None
        self.right = None
        self.value = value
        self.is_leaf = True


def _best_split_binary(X, y, w, feature_subset, min_leaf_weight=20.0):
    """Vectorized search over binary features.

    X: (n, p) float in {0,1}. y: (n,). w: (n,).
    Return (j_best, sse_best, val_left, val_right) hoặc None.
    """
    total_w = w.sum()
    if total_w <= 2 * min_leaf_weight:
        return None
    wy = w * y
    total_wy = wy.sum()
    total_wyy = float((wy * y).sum())

    X_sub = X[:, feature_subset]  # (n, p_sub)
    # w_left[j] = sum of w where X[:,j]==1
    w_left = X_sub.T @ w
    wy_left = X_sub.T @ wy
    wyy_left = X_sub.T @ (wy * y)

    w_right = total_w - w_left
    wy_right = total_wy - wy_left
    wyy_right = total_wyy - wyy_left

    valid = (w_left >= min_leaf_weight) & (w_right >= min_leaf_weight)
    if not valid.any():
        return None

    # Weighted SSE per side
    sse_left = wyy_left - np.where(w_left > 0, wy_left ** 2 / np.where(w_left > 0, w_left, 1.0), 0.0)
    sse_right = wyy_right - np.where(w_right > 0, wy_right ** 2 / np.where(w_right > 0, w_right, 1.0), 0.0)
    sse = np.where(valid, sse_left + sse_right, np.inf)

    j_local = int(np.argmin(sse))
    if not np.isfinite(sse[j_local]):
        return None
    j_global = feature_subset[j_local]
    val_left = float(wy_left[j_local] / w_left[j_local])
    val_right = float(wy_right[j_local] / w_right[j_local])
    return j_global, float(sse[j_local]), val_left, val_right


class DecisionTreeRegressor:
    def __init__(self, max_depth=5, min_leaf_weight=20.0, max_features=None, rng=None):
        self.max_depth = max_depth
        self.min_leaf_weight = min_leaf_weight
        self.max_features = max_features
        self.rng = rng if rng is not None else np.random.default_rng(0)
        self.root = None
        self._n_feat = None

    def _build(self, X, y, w, depth):
        node = DTNode(float((w * y).sum() / max(w.sum(), 1e-12)))
        if depth >= self.max_depth or len(y) < 2 or w.sum() < 2 * self.min_leaf_weight:
            return node
        if self.max_features is not None and self.max_features < self._n_feat:
            fs = self.rng.choice(self._n_feat, size=self.max_features, replace=False)
        else:
            fs = np.arange(self._n_feat)
        split = _best_split_binary(X, y, w, fs, self.min_leaf_weight)
        if split is None:
            return node
        j, _, vl, vr = split
        mask = X[:, j] > 0.5
        if mask.sum() == 0 or (~mask).sum() == 0:
            return node
        left = self._build(X[~mask], y[~mask], w[~mask], depth + 1)
        right = self._build(X[mask], y[mask], w[mask], depth + 1)
        node.is_leaf = False
        node.feature = j
        node.left = left
        node.right = right
        node.value = 0.0
        return node

    def fit(self, X, y, w=None):
        X = np.asarray(X, float); y = np.asarray(y, float)
        if w is None:
            w = np.ones_like(y)
        else:
            w = np.asarray(w, float)
        self._n_feat = X.shape[1]
        self.root = self._build(X, y, w, 0)
        return self

    def _predict_one(self, node, x):
        while not node.is_leaf:
            node = node.right if x[node.feature] > 0.5 else node.left
        return node.value

    def predict(self, X):
        X = np.asarray(X, float)
        out = np.empty(X.shape[0])
        for i in range(X.shape[0]):
            out[i] = self._predict_one(self.root, X[i])
        return out


# =====================================================================
# Random Forest (bagging + feature subsample)
# =====================================================================
class RandomForestRegressor:
    def __init__(self, n_estimators=30, max_depth=6, min_leaf_weight=50.0,
                 max_features=None, subsample=1.0, seed=0):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_leaf_weight = min_leaf_weight
        self.max_features = max_features
        self.subsample = subsample
        self.seed = seed
        self.trees = []

    def fit(self, X, y, w=None):
        X = np.asarray(X, float); y = np.asarray(y, float)
        if w is None:
            w = np.ones_like(y)
        else:
            w = np.asarray(w, float)
        n = X.shape[0]
        rng = np.random.default_rng(self.seed)
        self.trees = []
        sub_n = max(int(self.subsample * n), 1)
        mf = self.max_features or max(int(np.sqrt(X.shape[1])), 3)
        for b in range(self.n_estimators):
            idx = rng.choice(n, size=sub_n, replace=True)
            tree = DecisionTreeRegressor(max_depth=self.max_depth,
                                         min_leaf_weight=self.min_leaf_weight,
                                         max_features=mf,
                                         rng=np.random.default_rng(self.seed + b + 1))
            tree.fit(X[idx], y[idx], w[idx])
            self.trees.append(tree)
        return self

    def predict(self, X):
        preds = np.zeros(X.shape[0])
        for t in self.trees:
            preds += t.predict(X)
        return preds / len(self.trees)


# =====================================================================
# Gradient Boosting Regressor (Poisson deviance + log-link)
# Each tree fit to pseudo-residual r_i = y_i - mu_i (scaled by Exposure).
# Predictions additive in log-space : log(mu) = F(x) + offset.
# =====================================================================
class PoissonGBM:
    """Gradient boosting for Poisson count with offset=log(exposure).

    Minimise la déviance Poisson par descente en log-space.
    """

    def __init__(self, n_estimators=50, max_depth=4, learning_rate=0.1,
                 min_leaf_weight=100.0, max_features=None, subsample=0.8, seed=0):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.lr = learning_rate
        self.min_leaf_weight = min_leaf_weight
        self.max_features = max_features
        self.subsample = subsample
        self.seed = seed
        self.F0 = 0.0
        self.trees = []

    def fit(self, X, y, exposure):
        X = np.asarray(X, float); y = np.asarray(y, float)
        exposure = np.asarray(exposure, float)
        offset = np.log(np.clip(exposure, 1e-6, None))
        # Intercept : base rate
        self.F0 = float(np.log(max(y.sum(), 1e-6) / max(exposure.sum(), 1e-6)))
        F = np.full_like(y, self.F0)
        rng = np.random.default_rng(self.seed)
        n = X.shape[0]
        mf = self.max_features or max(int(np.sqrt(X.shape[1])), 3)
        sub_n = max(int(self.subsample * n), 1)
        self.trees = []
        for b in range(self.n_estimators):
            mu = np.exp(F + offset)
            # Newton step in log-space: residual = (y - mu)/mu, weight = mu
            # Tree fit sur cible = (y - mu)/mu , poids mu
            resid = (y - mu) / np.clip(mu, 1e-6, None)
            w = mu
            idx = rng.choice(n, size=sub_n, replace=False) if self.subsample < 1.0 else np.arange(n)
            tree = DecisionTreeRegressor(max_depth=self.max_depth,
                                         min_leaf_weight=self.min_leaf_weight,
                                         max_features=mf,
                                         rng=np.random.default_rng(self.seed + b + 1))
            tree.fit(X[idx], resid[idx], w[idx])
            pred = tree.predict(X)
            F = F + self.lr * pred
            self.trees.append(tree)
        return self

    def predict_log(self, X, offset=None):
        f = np.full(X.shape[0], self.F0)
        for t in self.trees:
            f = f + self.lr * t.predict(X)
        if offset is not None:
            return f + offset
        return f

    def predict_rate(self, X):
        """Return annualized frequency rate exp(F(x))."""
        return np.exp(self.predict_log(X))

    def predict_count(self, X, exposure):
        offset = np.log(np.clip(exposure, 1e-6, None))
        return np.exp(self.predict_log(X, offset))


class GammaGBM:
    """Gradient boosting for Gamma severity (log-link, no offset)."""

    def __init__(self, n_estimators=40, max_depth=4, learning_rate=0.1,
                 min_leaf_weight=20.0, max_features=None, subsample=0.8, seed=0):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.lr = learning_rate
        self.min_leaf_weight = min_leaf_weight
        self.max_features = max_features
        self.subsample = subsample
        self.seed = seed
        self.F0 = 0.0
        self.trees = []

    def fit(self, X, y):
        X = np.asarray(X, float); y = np.asarray(y, float)
        y = np.clip(y, 1e-3, None)
        self.F0 = float(np.log(y.mean()))
        F = np.full_like(y, self.F0)
        rng = np.random.default_rng(self.seed)
        n = X.shape[0]
        mf = self.max_features or max(int(np.sqrt(X.shape[1])), 3)
        sub_n = max(int(self.subsample * n), 1)
        self.trees = []
        for b in range(self.n_estimators):
            mu = np.exp(F)
            # Gamma deviance gradient: (y - mu)/mu; weight ~ 1 (unit dispersion)
            resid = (y - mu) / np.clip(mu, 1e-3, None)
            w = np.ones_like(mu)  # approximatif ; pour Gamma weight ~ 1/φ uniforme
            idx = rng.choice(n, size=sub_n, replace=False) if self.subsample < 1.0 else np.arange(n)
            tree = DecisionTreeRegressor(max_depth=self.max_depth,
                                         min_leaf_weight=self.min_leaf_weight,
                                         max_features=mf,
                                         rng=np.random.default_rng(self.seed + b + 1))
            tree.fit(X[idx], resid[idx], w[idx])
            pred = tree.predict(X)
            F = F + self.lr * pred
            self.trees.append(tree)
        return self

    def predict(self, X):
        f = np.full(X.shape[0], self.F0)
        for t in self.trees:
            f = f + self.lr * t.predict(X)
        return np.exp(f)


if __name__ == "__main__":
    # Smoke test
    rng = np.random.default_rng(0)
    n, p = 5000, 10
    X = (rng.random((n, p)) > 0.5).astype(float)
    true_beta = rng.normal(0, 0.3, p)
    mu = np.exp(-2.0 + X @ true_beta) * 0.5
    y = rng.poisson(mu)
    exposure = np.full(n, 0.5)
    gbm = PoissonGBM(n_estimators=20, max_depth=3, learning_rate=0.3)
    gbm.fit(X, y, exposure)
    pred = gbm.predict_count(X, exposure)
    print(f"[GBM smoke] sum_y={y.sum()} sum_pred={pred.sum():.1f}")

    # RF on continuous-ish target
    yr = mu
    rf = RandomForestRegressor(n_estimators=10, max_depth=4)
    rf.fit(X, yr)
    p_rf = rf.predict(X)
    print(f"[RF smoke] corr={np.corrcoef(yr, p_rf)[0,1]:.3f}")
