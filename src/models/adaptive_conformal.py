"""Statistically calibrated conformal prediction intervals with locally normalized Mondrian UQ."""
import math
from typing import Any, Dict

import numpy as np
from scipy.optimize import minimize
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold


def calibrate_adaptive_interval(
    pred_val: float,
    base_lower: float,
    base_upper: float,
    tanimoto_max: float,
    in_domain: bool = True,
) -> Dict[str, Any]:
    """Clamp conformal intervals cleanly to [3.0, 11.0] and annotate domain regime."""
    raw_low = min(float(base_lower), float(base_upper))
    raw_high = max(float(base_lower), float(base_upper))
    pred_clamped = round(min(max(3.0, float(pred_val)), 11.0), 2)

    low = min(max(3.0, round(raw_low, 2)), 11.0)
    high = max(low, min(11.0, round(raw_high, 2)))

    if raw_high - raw_low > 0.0 and low <= pred_clamped <= high:
        pass
    else:
        low = min(low, pred_clamped)
        high = max(high, pred_clamped)

    width = round(max(0.0, high - low), 2)

    if not in_domain:
        regime = "Out of Applicability Domain (Extrapolation)"
    elif tanimoto_max >= 0.70:
        regime = "High-Density Core (Tanimoto >= 0.70)"
    elif tanimoto_max >= 0.40:
        regime = "Standard Scaffold Space (0.40 <= Tanimoto < 0.70)"
    else:
        regime = "Scaffold Hop / Sparse Space (Tanimoto < 0.40)"

    return {
        "lower": low,
        "upper": high,
        "width": width,
        "confidence": 0.90,
        "regime": regime,
    }


def _finite_sample_conformal_quantile(scores: np.ndarray, alpha: float = 0.10) -> float:
    """Exact finite-sample split conformal quantile ceil((n + 1) * (1 - alpha)) / n."""
    s = np.asarray(scores, dtype=float)
    n = len(s)
    if n == 0:
        return 1.645
    k = int(math.ceil((n + 1) * (1.0 - alpha)))
    if k > n:
        return float(np.max(s))
    s_sorted = np.sort(s)
    return float(s_sorted[k - 1])


def _potency_bin_labels(mu: np.ndarray) -> np.ndarray:
    m = np.asarray(mu, dtype=float)
    return np.where(m < 6.0, "low", np.where(m < 7.5, "mid", "high"))


class MondrianNormalizedConformal:
    """Consensus-level locally normalized Mondrian split-conformal calibrator.

    1. Fits local uncertainty scale sigma(x) = c0 + c1 * sigma_epi(x) + c2 * (1 - tanimoto_max(x))
       by minimizing Gaussian NLL strictly on train_fit grouped OOF residuals.
    2. Checks ridge-stabilized linear mean recalibration strictly via grouped CV inside train_calib.
    3. Computes Mondrian normalized nonconformity scores s_i = |y_i - mu_cal_i| / sigma_i
       strictly on train_calib with hierarchical fallback (n_bin < min_bin_n -> global quantile).
    4. Never clamps valid intervals to [3.0, 11.0]. Shared identically by evaluator and predictor.
    """

    def __init__(self, alpha: float = 0.10, min_bin_n: int = 30):
        self.alpha = float(alpha)
        self.min_bin_n = int(min_bin_n)
        self.c0_ = 0.5
        self.c1_ = 0.0
        self.c2_ = 0.0
        self.recal_a_ = 1.0
        self.recal_b_ = 0.0
        self.recal_adopted_ = False
        self.q_global_ = 1.645
        self.q_bins_: Dict[str, float] = {}
        self.bin_counts_: Dict[str, int] = {}
        self.bin_status_: Dict[str, str] = {}
        self.distance_scaling_active_ = False
        self.calib_sigma_error_spearman_ = 0.0

    def fit_uncertainty_scale(
        self,
        abs_residuals_oof: np.ndarray,
        sigma_epi_oof: np.ndarray,
        tanimoto_oof: np.ndarray,
    ) -> "MondrianNormalizedConformal":
        r = np.asarray(abs_residuals_oof, dtype=float)
        epi = np.maximum(0.0, np.asarray(sigma_epi_oof, dtype=float))
        dist = np.clip(1.0 - np.asarray(tanimoto_oof, dtype=float), 0.0, 1.0)

        def nll(params):
            c0, c1, c2 = params
            sig = np.maximum(0.10, c0 + c1 * epi + c2 * dist)
            return float(np.mean(np.log(sig) + (r ** 2) / (2.0 * sig ** 2)))

        init_c0 = max(0.20, float(np.sqrt(np.mean(r ** 2)))) if len(r) else 0.5
        res = minimize(
            nll,
            x0=np.array([init_c0, 0.2, 0.2]),
            method="L-BFGS-B",
            bounds=[(0.15, 5.0), (0.0, 5.0), (0.0, 5.0)],
        )
        self.c0_, self.c1_, self.c2_ = [float(x) for x in res.x]
        return self

    def compute_scale(self, sigma_epi: np.ndarray, tanimoto_max: np.ndarray) -> np.ndarray:
        epi = np.maximum(0.0, np.asarray(sigma_epi, dtype=float))
        dist = np.clip(1.0 - np.asarray(tanimoto_max, dtype=float), 0.0, 1.0)
        return np.maximum(0.10, self.c0_ + self.c1_ * epi + self.c2_ * dist)

    def fit_calibration(
        self,
        y_calib: np.ndarray,
        mu_calib: np.ndarray,
        sigma_epi_calib: np.ndarray,
        tanimoto_calib: np.ndarray,
        groups_calib: np.ndarray,
    ) -> Dict[str, Any]:
        y = np.asarray(y_calib, dtype=float)
        mu = np.asarray(mu_calib, dtype=float)
        sigma = self.compute_scale(sigma_epi_calib, tanimoto_calib)
        groups = np.asarray(groups_calib)

        # Evaluate optional ridge-stabilized linear recalibration strictly inside train_calib via grouped CV
        n_unique_groups = len(np.unique(groups))
        if n_unique_groups >= 5 and len(y) >= 30:
            gkf = GroupKFold(n_splits=min(5, n_unique_groups))
            oof_recal = np.zeros_like(mu)
            for tr_i, va_i in gkf.split(mu.reshape(-1, 1), y, groups=groups):
                lr = Ridge(alpha=5.0)
                lr.fit(mu[tr_i].reshape(-1, 1), y[tr_i])
                oof_recal[va_i] = lr.predict(mu[va_i].reshape(-1, 1))
            rmse_raw = float(np.sqrt(np.mean((y - mu) ** 2)))
            rmse_rec = float(np.sqrt(np.mean((y - oof_recal) ** 2)))
            tail_mask = (y >= 7.5) | (y < 6.0)
            if np.any(tail_mask):
                tmae_raw = float(np.mean(np.abs(y[tail_mask] - mu[tail_mask])))
                tmae_rec = float(np.mean(np.abs(y[tail_mask] - oof_recal[tail_mask])))
                if (tmae_raw - tmae_rec >= 0.02) and (rmse_rec <= rmse_raw + 0.01):
                    lr_full = Ridge(alpha=5.0)
                    lr_full.fit(mu.reshape(-1, 1), y)
                    a_fit = float(lr_full.coef_[0])
                    if 0.7 <= a_fit <= 1.5:
                        self.recal_a_ = a_fit
                        self.recal_b_ = float(lr_full.intercept_)
                        self.recal_adopted_ = True

        mu_cal = self.apply_recalibration(mu)
        abs_err = np.abs(y - mu_cal)
        scores = abs_err / sigma

        # Verify distance scaling effectiveness strictly on train_calib
        if len(y) >= 10 and np.std(sigma) > 1e-8 and np.std(abs_err) > 1e-8:
            rho = spearmanr(sigma, abs_err).statistic
            self.calib_sigma_error_spearman_ = float(0.0 if np.isnan(rho) else rho)
        else:
            self.calib_sigma_error_spearman_ = 0.0
        self.distance_scaling_active_ = bool(self.c2_ > 0.05 and self.calib_sigma_error_spearman_ > 0.05)

        self.q_global_ = _finite_sample_conformal_quantile(scores, alpha=self.alpha)
        bins = _potency_bin_labels(mu_cal)
        self.q_bins_ = {}
        self.bin_counts_ = {}
        self.bin_status_ = {}
        for b in ("low", "mid", "high"):
            mask = bins == b
            n_b = int(np.sum(mask))
            self.bin_counts_[b] = n_b
            if n_b >= self.min_bin_n:
                self.q_bins_[b] = _finite_sample_conformal_quantile(scores[mask], alpha=self.alpha)
                self.bin_status_[b] = "mondrian_bin"
            else:
                self.q_bins_[b] = self.q_global_
                self.bin_status_[b] = "fallback_to_global"

        _, low, high = self.predict_intervals(mu, sigma_epi_calib, tanimoto_calib)
        calib_cov = float(np.mean((y >= low) & (y <= high)))
        calib_width = float(np.mean(high - low))
        calib_mae = float(np.mean(np.abs(y - mu_cal)))
        return {
            "calib_n": int(len(y)),
            "calib_mae": round(calib_mae, 5),
            "calib_coverage_90": round(calib_cov, 5),
            "calib_mean_width": round(calib_width, 5),
            "scale_params": {"c0": round(self.c0_, 5), "c1": round(self.c1_, 5), "c2": round(self.c2_, 5)},
            "distance_scaling_active": self.distance_scaling_active_,
            "calib_sigma_error_spearman": round(self.calib_sigma_error_spearman_, 4),
            "recal_adopted": self.recal_adopted_,
            "recal_a": round(self.recal_a_, 5),
            "recal_b": round(self.recal_b_, 5),
            "q_global": round(self.q_global_, 5),
            "q_bins": {k: round(v, 5) for k, v in self.q_bins_.items()},
            "bin_counts": dict(self.bin_counts_),
            "bin_status": dict(self.bin_status_),
        }

    def apply_recalibration(self, mu: np.ndarray) -> np.ndarray:
        m = np.asarray(mu, dtype=float)
        if not self.recal_adopted_:
            return m
        return self.recal_a_ * m + self.recal_b_

    def predict_intervals(
        self,
        mu_raw: np.ndarray,
        sigma_epi: np.ndarray,
        tanimoto_max: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        mu_cal = self.apply_recalibration(mu_raw)
        sigma = self.compute_scale(sigma_epi, tanimoto_max)
        bins = _potency_bin_labels(mu_cal)
        q_arr = np.array([self.q_bins_.get(str(b), self.q_global_) for b in bins], dtype=float)
        hw = q_arr * sigma
        return mu_cal, mu_cal - hw, mu_cal + hw
