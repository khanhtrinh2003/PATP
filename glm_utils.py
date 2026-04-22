"""
glm_utils.py
=============
Thư viện GLM bằng numpy thuần phục vụ TP1+TP2 PATP M2 Actuariat ISFA.

Các mô hình được implement:
- GLM Poisson (log-link) qua IRLS với offset
- GLM Binomial Negative (log-link) qua IRLS + tối ưu theta Newton
- ZIP (Zero-Inflated Poisson) qua thuật toán EM
- Hurdle Poisson (Zero-Modified) = logistic + zero-truncated Poisson MLE
- GLM Gamma (log-link) qua IRLS
- GLM Inverse Gaussian (log-link) qua IRLS
- Lognormal = OLS trên log(Y) + correction sigma^2/2

Mỗi mô hình trả về object có: coef_, se_, llf, aic, bic, deviance, n, k,
predict(X, offset), summary_table (DataFrame), dispersion.

Author: ISFA / PATP TP build, 2025-2026
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from dataclasses import dataclass, field


# ---------------------------------------------------------------------------
# 1. Công cụ chung
# ---------------------------------------------------------------------------

def build_design(df: pd.DataFrame, formula_terms: list[str], ref_levels: dict | None = None,
                 add_intercept: bool = True) -> tuple[np.ndarray, list[str]]:
    """Build design matrix X từ DataFrame với các biến qualitative được dummy encode.

    formula_terms: danh sách tên cột.
    ref_levels: {col: ref_level} để loại modality reference.
    """
    ref_levels = ref_levels or {}
    cols, names = [], []
    if add_intercept:
        cols.append(np.ones(len(df)))
        names.append("(Intercept)")
    for term in formula_terms:
        s = df[term]
        if s.dtype.name == "object" or str(s.dtype).startswith("category") or s.dtype == "bool":
            levels = sorted(s.dropna().unique().tolist())
            if term in ref_levels:
                ref = ref_levels[term]
                if ref in levels:
                    levels.remove(ref)
                    levels = [ref] + levels
            else:
                ref = levels[0]
            for lv in levels:
                if lv == ref:
                    continue
                cols.append((s == lv).astype(float).values)
                names.append(f"{term}[T.{lv}]")
        else:
            cols.append(s.astype(float).values)
            names.append(term)
    X = np.column_stack(cols)
    return X, names


def _safe_log(x, eps=1e-12):
    return np.log(np.clip(x, eps, None))


# ---------------------------------------------------------------------------
# 2. GLM IRLS general engine (log-link, exponential family)
# ---------------------------------------------------------------------------

@dataclass
class GLMResult:
    family: str
    coef_: np.ndarray
    se_: np.ndarray
    names: list
    llf: float
    aic: float
    bic: float
    deviance: float
    dispersion: float
    n: int
    k: int
    fitted: np.ndarray
    converged: bool
    iters: int
    y: np.ndarray = field(default=None)
    offset: np.ndarray = field(default=None)

    @property
    def summary(self) -> pd.DataFrame:
        z = self.coef_ / np.where(self.se_ > 0, self.se_, np.nan)
        from math import erf, sqrt
        p = 2 * (1 - 0.5 * (1 + np.vectorize(lambda zz: erf(zz / sqrt(2)))(np.abs(z))))
        return pd.DataFrame({
            "term": self.names,
            "estimate": self.coef_,
            "std.error": self.se_,
            "z.value": z,
            "p.value": p,
        })

    def predict(self, X, offset=None):
        eta = X @ self.coef_
        if offset is not None:
            eta = eta + offset
        return np.exp(eta)


def _irls(y, X, family, offset=None, weights=None, max_iter=50, tol=1e-8):
    """IRLS cho Poisson/Gamma/InverseGaussian/NegBin (with known theta) with log-link."""
    n, k = X.shape
    if offset is None:
        offset = np.zeros(n)
    if weights is None:
        weights = np.ones(n)

    # initial mu
    if family in ("poisson", "negbin"):
        mu = np.maximum(y, 0.1)
    elif family == "gamma":
        mu = np.where(y > 0, y, y[y > 0].mean())
    elif family == "invgauss":
        mu = np.where(y > 0, y, y[y > 0].mean())
    else:
        mu = y.copy()

    eta = np.log(mu) - offset
    beta = np.zeros(k)
    converged = False
    for it in range(max_iter):
        # link: log => dmu/deta = mu
        # weights (for variance function V(mu)):
        # poisson: V=mu
        # negbin (theta known): V = mu + mu^2/theta
        # gamma: V=mu^2
        # invgauss: V=mu^3
        if family == "poisson":
            W = weights * mu  # w_i = mu because variance function cancels with link^2
        elif family == "negbin":
            theta = family.theta if hasattr(family, "theta") else _irls.theta
            W = weights * mu / (1 + mu / theta)
        elif family == "gamma":
            W = weights * np.ones_like(mu)  # because V*dlink^2 = mu^2 * (1/mu)^2 = 1
        elif family == "invgauss":
            W = weights * (1.0 / mu)  # V=mu^3, dlink^2=1/mu^2 => 1/mu
        else:
            raise ValueError(family)

        # working response (β-part only, offset excluded)
        z = eta - offset + (y - mu) / np.clip(mu, 1e-12, None)

        # weighted least squares
        WX = X * W[:, None]
        XtWX = X.T @ WX
        XtWz = X.T @ (W * z)
        try:
            new_beta = np.linalg.solve(XtWX, XtWz)
        except np.linalg.LinAlgError:
            new_beta = np.linalg.lstsq(XtWX, XtWz, rcond=None)[0]

        if np.max(np.abs(new_beta - beta)) < tol:
            beta = new_beta
            converged = True
            break
        beta = new_beta
        eta = X @ beta + offset
        eta = np.clip(eta, -30, 30)
        mu = np.exp(eta)

    # covariance
    try:
        cov = np.linalg.inv(XtWX)
    except np.linalg.LinAlgError:
        cov = np.linalg.pinv(XtWX)

    # log-likelihood & deviance
    if family == "poisson":
        # Pois lik: sum(y*log(mu) - mu - lgamma(y+1))
        from math import lgamma
        lg = np.vectorize(lgamma)
        llf = np.sum(y * _safe_log(mu) - mu - lg(y + 1))
        yl = np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / mu), 0.0)
        dev = 2 * np.sum(yl - (y - mu))
        dispersion = 1.0
    elif family == "negbin":
        from math import lgamma
        lg = np.vectorize(lgamma)
        theta = _irls.theta
        llf = np.sum(lg(y + theta) - lg(theta) - lg(y + 1)
                     + theta * np.log(theta / (theta + mu))
                     + y * np.log(np.clip(mu / (theta + mu), 1e-300, None)))
        yl = np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / mu), 0.0)
        dev = 2 * np.sum(
            yl - (y + theta) * np.log((y + theta) / (mu + theta))
        )
        dispersion = 1.0
    elif family == "gamma":
        # Estimate dispersion (Pearson)
        pearson = np.sum((y - mu) ** 2 / mu ** 2) / max(n - k, 1)
        dispersion = pearson
        # gamma log-lik (with shape alpha = 1/dispersion)
        from math import lgamma
        alpha = 1.0 / dispersion
        llf = np.sum(
            alpha * np.log(alpha / mu) - lgamma(alpha) + (alpha - 1) * np.log(y) - alpha * y / mu
        )
        dev = 2 * np.sum(-np.log(y / mu) + (y - mu) / mu)
    elif family == "invgauss":
        pearson = np.sum((y - mu) ** 2 / mu ** 3) / max(n - k, 1)
        dispersion = pearson
        # IG log-lik
        llf = np.sum(-0.5 * np.log(2 * np.pi * dispersion * y ** 3)
                     - (y - mu) ** 2 / (2 * dispersion * y * mu ** 2))
        dev = np.sum((y - mu) ** 2 / (mu ** 2 * y))
    else:
        raise ValueError(family)

    se = np.sqrt(np.diag(cov) * (dispersion if family in ("gamma", "invgauss") else 1.0))
    aic = -2 * llf + 2 * k
    bic = -2 * llf + np.log(n) * k

    return GLMResult(
        family=family,
        coef_=beta,
        se_=se,
        names=None,
        llf=llf, aic=aic, bic=bic, deviance=dev, dispersion=dispersion,
        n=n, k=k, fitted=mu, converged=converged, iters=it + 1,
        y=y, offset=offset,
    )


def fit_poisson(y, X, offset=None, names=None):
    res = _irls(y, X, "poisson", offset=offset)
    res.names = names
    return res


def fit_gamma(y, X, names=None):
    res = _irls(y, X, "gamma")
    res.names = names
    return res


def fit_invgauss(y, X, names=None):
    res = _irls(y, X, "invgauss")
    res.names = names
    return res


# ---------------------------------------------------------------------------
# 3. Negative Binomial
# ---------------------------------------------------------------------------

def fit_negbin(y, X, offset=None, names=None, theta_init=1.0, max_outer=30, tol=1e-6):
    """Fit NB type II bằng alternating IRLS(given theta) + Newton update theta."""
    from math import lgamma, log
    lg = np.vectorize(lgamma)

    theta = theta_init
    for outer in range(max_outer):
        _irls.theta = theta
        res = _irls(y, X, "negbin", offset=offset)
        mu = res.fitted
        # update theta via ML (profile): maximize over theta with mu fixed
        def negll(t):
            if t <= 0:
                return np.inf
            return -np.sum(lg(y + t) - lg(t) - lg(y + 1)
                           + t * np.log(t / (t + mu)) + y * np.log(mu / (t + mu)))
        # 1D search bracket
        from math import log, exp
        # simple golden-section
        a, b = 0.01, 200.0
        phi = (1 + 5 ** 0.5) / 2
        c = b - (b - a) / phi
        d = a + (b - a) / phi
        for _ in range(80):
            if negll(c) < negll(d):
                b = d
            else:
                a = c
            c = b - (b - a) / phi
            d = a + (b - a) / phi
        new_theta = (a + b) / 2
        if abs(new_theta - theta) < tol * max(theta, 1):
            theta = new_theta
            break
        theta = new_theta
    _irls.theta = theta
    res = _irls(y, X, "negbin", offset=offset)
    res.names = names
    res.dispersion = 1.0 / theta  # alpha
    res.theta = theta
    return res


# ---------------------------------------------------------------------------
# 4. Lognormal (OLS on log Y)
# ---------------------------------------------------------------------------

@dataclass
class LognormalResult:
    coef_: np.ndarray
    se_: np.ndarray
    names: list
    sigma: float
    llf: float
    aic: float
    bic: float
    r2: float
    n: int
    k: int
    fitted_mean: np.ndarray  # E[Y] = exp(Xb + sigma^2/2)

    def predict(self, X):
        eta = X @ self.coef_
        return np.exp(eta + self.sigma ** 2 / 2.0)

    @property
    def summary(self) -> pd.DataFrame:
        z = self.coef_ / np.where(self.se_ > 0, self.se_, np.nan)
        from math import erf, sqrt
        p = 2 * (1 - 0.5 * (1 + np.vectorize(lambda zz: erf(zz / sqrt(2)))(np.abs(z))))
        return pd.DataFrame({
            "term": self.names, "estimate": self.coef_,
            "std.error": self.se_, "t.value": z, "p.value": p,
        })


def fit_lognormal(y, X, names=None):
    logy = np.log(y)
    n, k = X.shape
    beta, *_ = np.linalg.lstsq(X, logy, rcond=None)
    resid = logy - X @ beta
    sigma2 = np.sum(resid ** 2) / (n - k)
    cov = np.linalg.inv(X.T @ X) * sigma2
    se = np.sqrt(np.diag(cov))
    llf = -0.5 * n * (np.log(2 * np.pi * sigma2) + 1)
    aic = -2 * llf + 2 * (k + 1)  # +1 for sigma
    bic = -2 * llf + np.log(n) * (k + 1)
    ss_tot = np.sum((logy - logy.mean()) ** 2)
    r2 = 1 - np.sum(resid ** 2) / ss_tot
    fitted_mean = np.exp(X @ beta + sigma2 / 2)
    return LognormalResult(beta, se, names, np.sqrt(sigma2), llf, aic, bic, r2, n, k, fitted_mean)


# ---------------------------------------------------------------------------
# 5. ZIP (Zero-Inflated Poisson) - EM algorithm
# ---------------------------------------------------------------------------

@dataclass
class ZIPResult:
    beta_count: np.ndarray
    beta_zero: np.ndarray
    names_count: list
    names_zero: list
    se_count: np.ndarray
    se_zero: np.ndarray
    llf: float
    aic: float
    bic: float
    n: int
    k_count: int
    k_zero: int
    fitted: np.ndarray  # E[Y|X] = (1-pi)*lambda

    def predict(self, Xc, Xz, offset_c=None):
        eta_c = Xc @ self.beta_count
        if offset_c is not None:
            eta_c = eta_c + offset_c
        lam = np.exp(np.clip(eta_c, -30, 30))
        pi = 1.0 / (1.0 + np.exp(-np.clip(Xz @ self.beta_zero, -30, 30)))
        return (1 - pi) * lam


def fit_zip(y, Xc, Xz, offset=None, names_count=None, names_zero=None,
            max_iter=60, tol=1e-6):
    """EM for Zero-Inflated Poisson. Offset only goes in count part."""
    from math import lgamma
    lg = np.vectorize(lgamma)
    n = len(y)
    if offset is None:
        offset = np.zeros(n)

    # initial: estimate pi as mass of extra zeros
    p_zero = float((y == 0).mean())
    # init lambda by Poisson mean of y>0
    mu0 = max(y.mean(), 0.1)
    beta_c = np.zeros(Xc.shape[1]); beta_c[0] = np.log(mu0)
    beta_z = np.zeros(Xz.shape[1]); beta_z[0] = np.log(max(p_zero, 0.02) / (1 - max(p_zero, 0.02)))

    llf_old = -np.inf
    for it in range(max_iter):
        eta_c = Xc @ beta_c + offset
        lam = np.exp(np.clip(eta_c, -30, 30))
        eta_z = Xz @ beta_z
        pi = 1.0 / (1.0 + np.exp(-np.clip(eta_z, -30, 30)))

        # E-step: expected membership in structural zero class among y==0
        # P(Z=1 | y=0) = pi / (pi + (1-pi)*exp(-lam))
        with np.errstate(over="ignore"):
            e_lam = np.exp(-lam)
        tau = np.where(y == 0, pi / np.clip(pi + (1 - pi) * e_lam, 1e-12, None), 0.0)

        # M-step:
        # Update zero model by weighted logistic regression with weight tau vs 1-tau
        # Treat as binary outcome: z_i=1 (structural zero) with prob tau_i
        # Use Newton-Raphson for logistic
        beta_z = _logistic_newton(tau, Xz, weights=np.ones(n), beta_init=beta_z)

        # Update count model by weighted Poisson with weights (1 - tau_i) (since tau=1 means zero from structural class, not count)
        w_count = 1 - tau
        beta_c = _weighted_poisson_irls(y, Xc, offset=offset, weights=w_count, beta_init=beta_c)

        # log-likelihood
        eta_c = Xc @ beta_c + offset
        lam = np.exp(np.clip(eta_c, -30, 30))
        eta_z = Xz @ beta_z
        pi = 1.0 / (1.0 + np.exp(-np.clip(eta_z, -30, 30)))

        ll = np.where(y == 0,
                      np.log(np.clip(pi + (1 - pi) * np.exp(-lam), 1e-300, None)),
                      np.log(np.clip(1 - pi, 1e-300, None))
                      + y * np.log(np.clip(lam, 1e-300, None)) - lam - lg(y + 1))
        llf = ll.sum()
        if abs(llf - llf_old) < tol:
            break
        llf_old = llf

    # SE via observed information - approximate by block inverse
    # For ZIP: Ic = sum over i with y_i>0 of (1-pi)*lam of x x'
    #               + zero contribution approximate as (1-tau_i)*mu_i for y=0
    # Simpler: ignore zero inflation, use Poisson Fisher X'WX with W = mu*(1-tau) weights
    eta_c = Xc @ beta_c + offset
    lam = np.exp(np.clip(eta_c, -30, 30))
    eta_z = Xz @ beta_z
    pi = 1 / (1 + np.exp(-np.clip(eta_z, -30, 30)))
    tau_fin = np.where(y == 0, pi / np.clip(pi + (1 - pi) * np.exp(-lam), 1e-12, None), 0.0)
    Wc = np.clip(lam * (1 - tau_fin), 1e-12, None)
    Wz = np.clip(pi * (1 - pi), 1e-12, None)
    try:
        cov_c = np.linalg.inv(Xc.T @ (Xc * Wc[:, None]))
    except np.linalg.LinAlgError:
        cov_c = np.linalg.pinv(Xc.T @ (Xc * Wc[:, None]))
    try:
        cov_z = np.linalg.inv(Xz.T @ (Xz * Wz[:, None]))
    except np.linalg.LinAlgError:
        cov_z = np.linalg.pinv(Xz.T @ (Xz * Wz[:, None]))
    se_c = np.sqrt(np.clip(np.diag(cov_c), 0, None))
    se_z = np.sqrt(np.clip(np.diag(cov_z), 0, None))

    fitted = (1 - pi) * lam
    k = Xc.shape[1] + Xz.shape[1]
    aic = -2 * llf + 2 * k
    bic = -2 * llf + np.log(n) * k

    return ZIPResult(beta_c, beta_z, names_count, names_zero,
                     se_c, se_z, llf, aic, bic, n, Xc.shape[1], Xz.shape[1], fitted)


def _logistic_newton(y, X, weights=None, beta_init=None, max_iter=30, tol=1e-7):
    """Weighted logistic regression Newton-Raphson (y can be continuous in [0,1])."""
    n, k = X.shape
    if weights is None:
        weights = np.ones(n)
    beta = beta_init.copy() if beta_init is not None else np.zeros(k)
    for _ in range(max_iter):
        eta = X @ beta
        p = 1 / (1 + np.exp(-np.clip(eta, -30, 30)))
        W = weights * p * (1 - p)
        g = X.T @ (weights * (y - p))
        H = X.T @ (X * W[:, None])
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(H, g, rcond=None)[0]
        beta = beta + step
        if np.max(np.abs(step)) < tol:
            break
    return beta


def _weighted_poisson_irls(y, X, offset=None, weights=None, beta_init=None, max_iter=40, tol=1e-7):
    n, k = X.shape
    if offset is None:
        offset = np.zeros(n)
    if weights is None:
        weights = np.ones(n)
    beta = beta_init.copy() if beta_init is not None else np.zeros(k)
    for _ in range(max_iter):
        eta = X @ beta + offset
        mu = np.exp(np.clip(eta, -30, 30))
        W = weights * mu
        z = eta - offset + (y - mu) / np.clip(mu, 1e-12, None)
        WX = X * W[:, None]
        XtWX = X.T @ WX
        XtWz = X.T @ (W * z)
        try:
            new_beta = np.linalg.solve(XtWX, XtWz)
        except np.linalg.LinAlgError:
            new_beta = np.linalg.lstsq(XtWX, XtWz, rcond=None)[0]
        if np.max(np.abs(new_beta - beta)) < tol:
            beta = new_beta
            break
        beta = new_beta
    return beta
# (patch applied for offset correction)


def _numerical_se(neg_loglik, beta, args, h=1e-4):
    """Approximate Hessian via finite differences."""
    k = len(beta)
    H = np.zeros((k, k))
    f0 = neg_loglik(beta, *args)
    for i in range(k):
        for j in range(i, k):
            ei = np.zeros(k); ei[i] = h
            ej = np.zeros(k); ej[j] = h
            fpp = neg_loglik(beta + ei + ej, *args)
            fpm = neg_loglik(beta + ei - ej, *args)
            fmp = neg_loglik(beta - ei + ej, *args)
            fmm = neg_loglik(beta - ei - ej, *args)
            H[i, j] = H[j, i] = (fpp - fpm - fmp + fmm) / (4 * h * h)
    try:
        cov = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        cov = np.linalg.pinv(H)
    return np.sqrt(np.clip(np.diag(cov), 0, None))


def _zip_negll_c(beta_c, y, Xc, Xz, beta_z, offset):
    from math import lgamma
    lg = np.vectorize(lgamma)
    eta_c = Xc @ beta_c + offset
    lam = np.exp(np.clip(eta_c, -30, 30))
    pi = 1 / (1 + np.exp(-np.clip(Xz @ beta_z, -30, 30)))
    ll = np.where(y == 0,
                  np.log(np.clip(pi + (1 - pi) * np.exp(-lam), 1e-300, None)),
                  np.log(np.clip(1 - pi, 1e-300, None))
                  + y * np.log(np.clip(lam, 1e-300, None)) - lam - lg(y + 1))
    return -ll.sum()


def _zip_negll_z(beta_z, y, Xc, Xz, beta_c, offset):
    return _zip_negll_c(beta_c, y, Xc, Xz, beta_z, offset)


# ---------------------------------------------------------------------------
# 6. Hurdle Poisson (Zero-Modified Poisson)
# ---------------------------------------------------------------------------

@dataclass
class HurdleResult:
    beta_hurdle: np.ndarray  # logistic for P(Y>0)
    beta_count: np.ndarray   # zero-truncated Poisson
    names_hurdle: list
    names_count: list
    se_hurdle: np.ndarray
    se_count: np.ndarray
    llf: float
    aic: float
    bic: float
    n: int

    def predict(self, Xh, Xc, offset_c=None):
        p = 1 / (1 + np.exp(-np.clip(Xh @ self.beta_hurdle, -30, 30)))
        eta_c = Xc @ self.beta_count
        if offset_c is not None:
            eta_c = eta_c + offset_c
        lam = np.exp(np.clip(eta_c, -30, 30))
        # E[Y] = p * lam / (1 - exp(-lam))  (zero-truncated Poisson mean)
        denom = 1 - np.exp(-lam)
        return p * lam / np.clip(denom, 1e-12, None)


def fit_hurdle(y, Xh, Xc, offset=None, names_hurdle=None, names_count=None,
               max_iter=80, tol=1e-7):
    """Hurdle model: two-part estimation.
    - Part 1: logistic for P(Y>0)
    - Part 2: Zero-truncated Poisson for Y|Y>0
    Models are independent in likelihood (can be fit separately).
    """
    n = len(y)
    if offset is None:
        offset = np.zeros(n)
    z = (y > 0).astype(float)

    # Part 1: logistic
    beta_h = _logistic_newton(z, Xh, beta_init=np.zeros(Xh.shape[1]))
    eta_h = Xh @ beta_h
    p = 1 / (1 + np.exp(-np.clip(eta_h, -30, 30)))

    # Part 2: zero-truncated Poisson via Newton-Raphson on log-lik
    # log-lik for y_i > 0: y_i * log(lam_i) - lam_i - log(1 - exp(-lam_i)) - log(y_i!)
    idx = y > 0
    y_pos = y[idx]
    Xc_pos = Xc[idx]
    off_pos = offset[idx]
    beta_c = np.zeros(Xc.shape[1])
    # initialize with Poisson ignoring truncation
    beta_c = _weighted_poisson_irls(y_pos, Xc_pos, offset=off_pos, beta_init=beta_c)

    for it in range(max_iter):
        eta = Xc_pos @ beta_c + off_pos
        lam = np.exp(np.clip(eta, -30, 30))
        # derivative w.r.t. eta: dl/deta = y - lam - lam*exp(-lam)/(1-exp(-lam))
        q = 1 - np.exp(-lam)
        # Score: (y - lam - lam * exp(-lam)/q)
        # Simpler: gradient wrt beta = X.T @ (y - mu*)  where mu* = lam/(1-exp(-lam))  (E[Y|Y>0])
        # More accurately, dlnL/dbeta = X.T @ (y - lam - lam*exp(-lam)/q)
        # Wait: y_i = lam + lam*exp(-lam)/q when at MLE => X.T @ (y - mu_trunc) = 0 with mu_trunc = lam/(1-exp(-lam))
        mu_trunc = lam / np.clip(q, 1e-12, None)
        grad = Xc_pos.T @ (y_pos - mu_trunc)
        # Hessian ~ - X.T @ diag(var(Y|Y>0)) @ X ; var for trunc Pois = lam + lam^2 - lam^2 * exp(-lam)/q - (lam/q - lam)^2 ... use IRLS weight = mu_trunc * (1 - lam*exp(-lam)/q)
        # approximate: use weight = mu_trunc
        W = np.clip(mu_trunc, 1e-12, None)
        H = -(Xc_pos.T @ (Xc_pos * W[:, None]))
        try:
            step = -np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            step = -np.linalg.lstsq(H, grad, rcond=None)[0]
        new_beta = beta_c + step
        if np.max(np.abs(step)) < tol:
            beta_c = new_beta
            break
        beta_c = new_beta

    # llf
    from math import lgamma
    lg = np.vectorize(lgamma)
    # Part 1 (binary)
    eta_h = Xh @ beta_h
    p_full = 1 / (1 + np.exp(-np.clip(eta_h, -30, 30)))
    ll_h = np.sum(z * np.log(np.clip(p_full, 1e-300, None))
                  + (1 - z) * np.log(np.clip(1 - p_full, 1e-300, None)))
    # Part 2 (zero-trunc Poisson over y>0)
    eta_c = Xc_pos @ beta_c + off_pos
    lam = np.exp(np.clip(eta_c, -30, 30))
    ll_c = np.sum(y_pos * np.log(lam) - lam - np.log(np.clip(1 - np.exp(-lam), 1e-300, None)) - lg(y_pos + 1))
    llf = ll_h + ll_c

    # SE approximate
    eta_h_full = Xh @ beta_h
    p_full = 1 / (1 + np.exp(-np.clip(eta_h_full, -30, 30)))
    W_h = p_full * (1 - p_full)
    cov_h = np.linalg.pinv(Xh.T @ (Xh * W_h[:, None]))
    se_h = np.sqrt(np.clip(np.diag(cov_h), 0, None))

    W_c = np.clip(lam / np.clip(1 - np.exp(-lam), 1e-12, None), 1e-12, None)
    cov_c = np.linalg.pinv(Xc_pos.T @ (Xc_pos * W_c[:, None]))
    se_c = np.sqrt(np.clip(np.diag(cov_c), 0, None))

    k = Xh.shape[1] + Xc.shape[1]
    aic = -2 * llf + 2 * k
    bic = -2 * llf + np.log(n) * k

    return HurdleResult(
        beta_h, beta_c, names_hurdle, names_count, se_h, se_c,
        llf, aic, bic, n
    )


# ---------------------------------------------------------------------------
# 7. Convenience: goodness-of-fit table
# ---------------------------------------------------------------------------

def gof_row(name, model):
    return {
        "model": name,
        "logLik": float(model.llf),
        "AIC": float(model.aic),
        "BIC": float(model.bic),
    }
