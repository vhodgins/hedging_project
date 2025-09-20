from __future__ import annotations
import numpy as np
from scipy.stats import norm
from typing import Tuple


class GreeksComputationMixin:
    # --- delta using helpers ---
    def _black_scholes_price(
        self,
        S: np.ndarray,
        X: np.ndarray,
        T: np.ndarray,
        r: float,
        q: float,
        sigma: float,
        quantity_vec: np.ndarray,
        is_calls: np.ndarray | None = None,
    ) -> np.ndarray:
        S_mat, K_mat, T_safe, call_mask, expired = self._broadcast_inputs(S, X, T, is_calls)

        d1 = self._d1(S_mat, K_mat, T_safe, r, q, sigma)
        d2 = self._d2(d1, sigma, T_safe)
        disc_r, disc_q = self._disc_factors(T_safe, r, q)

        call_price = S_mat * disc_q * norm.cdf(d1) - K_mat * disc_r * norm.cdf(d2)
        put_price  = K_mat * disc_r * norm.cdf(-d2) - S_mat * disc_q * norm.cdf(-d1)

        price_mat = np.where(call_mask, call_price, put_price)

        intrinsic_call = np.maximum(S_mat - K_mat, 0.0)
        intrinsic_put  = np.maximum(K_mat - S_mat, 0.0)
        intrinsic = np.where(call_mask, intrinsic_call, intrinsic_put)
        price_mat = np.where(expired, intrinsic, price_mat)

        qty = np.asarray(quantity_vec, dtype=float)[None, :]
        return price_mat * qty


    def _delta(self, S: np.ndarray, X: np.ndarray, T: np.ndarray, 
            r: float, q: float, sigma: float, quantity_vec: np.ndarray, 
            is_calls: np.ndarray | None = None) -> np.ndarray:

        S_mat, K_mat, T_safe, call_mask, expired = self._broadcast_inputs(S, X, T, is_calls)

        d1 = self._d1(S_mat, K_mat, T_safe, r, q, sigma)
        _, disc_q = self._disc_factors(T_safe, r, q)

        delta_calls = disc_q * norm.cdf(d1)
        delta_puts  = disc_q * (norm.cdf(d1) - 1.0)

        delta_matrix = np.where(call_mask, delta_calls, delta_puts)
        delta_matrix = np.where(expired, 0.0, delta_matrix)

        # scale by quantity and contract size if desired
        qty = np.asarray(quantity_vec, dtype=float)[None, :]     # (1, n_opts)
        contract_size = getattr(self, "contract_size", 100) if hasattr(self, "contract_size") else 100
        return delta_matrix * qty
        
    def _d2(self, d1: np.ndarray, sigma: float, T_safe: np.ndarray):
        return d1 - sigma * np.sqrt(T_safe)

    def _gamma(self, S: np.ndarray, X: np.ndarray, T: np.ndarray,
            r: float, q: float, sigma: float, quantity_vec: np.ndarray,
            is_calls: np.ndarray | None = None) -> np.ndarray:
        S_mat, K_mat, T_safe, call_mask, expired = self._broadcast_inputs(S, X, T, is_calls)
        d1 = self._d1(S_mat, K_mat, T_safe, r, q, sigma)
        _, disc_q = self._disc_factors(T_safe, r, q)

        gamma_mat = disc_q * norm.pdf(d1) / (S_mat * sigma * np.sqrt(T_safe))
        gamma_mat = np.where(expired, 0.0, gamma_mat)

        qty = np.asarray(quantity_vec, dtype=float)[None, :]
        return gamma_mat * qty

    def _vega(self, S: np.ndarray, X: np.ndarray, T: np.ndarray,
            r: float, q: float, sigma: float, quantity_vec: np.ndarray,
            is_calls: np.ndarray | None = None) -> np.ndarray:
        S_mat, K_mat, T_safe, call_mask, expired = self._broadcast_inputs(S, X, T, is_calls)
        d1 = self._d1(S_mat, K_mat, T_safe, r, q, sigma)
        _, disc_q = self._disc_factors(T_safe, r, q)

        vega_mat = S_mat * disc_q * norm.pdf(d1) * np.sqrt(T_safe)
        vega_mat = np.where(expired, 0.0, vega_mat)

        qty = np.asarray(quantity_vec, dtype=float)[None, :]
        return vega_mat * qty

    def _theta(self, S: np.ndarray, X: np.ndarray, T: np.ndarray,
            r: float, q: float, sigma: float, quantity_vec: np.ndarray,
            is_calls: np.ndarray | None = None) -> np.ndarray:
        S_mat, K_mat, T_safe, call_mask, expired = self._broadcast_inputs(S, X, T, is_calls)
        d1 = self._d1(S_mat, K_mat, T_safe, r, q, sigma)
        d2 = self._d2(d1, sigma, T_safe)
        disc_r, disc_q = self._disc_factors(T_safe, r, q)

        theta_call = -(S_mat * disc_q * norm.pdf(d1) * sigma) / (2.0 * np.sqrt(T_safe)) \
                    - r * K_mat * disc_r * norm.cdf(d2) \
                    + q * S_mat * disc_q * norm.cdf(d1)

        theta_put  = -(S_mat * disc_q * norm.pdf(d1) * sigma) / (2.0 * np.sqrt(T_safe)) \
                    + r * K_mat * disc_r * norm.cdf(-d2) \
                    - q * S_mat * disc_q * norm.cdf(-d1)

        theta_mat = np.where(call_mask, theta_call, theta_put)
        theta_mat = np.where(expired, 0.0, theta_mat)

        qty = np.asarray(quantity_vec, dtype=float)[None, :]
        return theta_mat * qty 



    def _broadcast_inputs(
        self, S: np.ndarray, X: np.ndarray, T: np.ndarray, is_calls: np.ndarray | None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        S_mat = np.asarray(S, dtype=float)[:, None]      # (n_dates, 1)
        K_mat = np.asarray(X, dtype=float)[None, :]      # (1, n_opts)
        T_raw = np.asarray(T, dtype=float)               # can be negative
        T_safe = np.maximum(T_raw, 1e-12)
        if is_calls is None:
            call_mask = np.ones(K_mat.shape[1], dtype=bool)[None, :]
        else:
            call_mask = np.asarray(is_calls, dtype=bool)[None, :]
        expired_mask = T_raw <= 0.0                      # (n_dates, n_opts)
        return S_mat, K_mat, T_safe, call_mask, expired_mask

    def _d1(self, S_mat: np.ndarray, K_mat: np.ndarray, T_safe: np.ndarray, r: float, q: float, sigma: float):
        num = np.log(S_mat / K_mat) + (r - q + 0.5 * sigma**2) * T_safe
        den = sigma * np.sqrt(T_safe)
        return num / den


    def _disc_factors(self, T_safe: np.ndarray, r: float, q: float):
        disc_r = np.exp(-r * T_safe)
        disc_q = np.exp(-q * T_safe)
        return disc_r, disc_q


    def _coerce_dates_arg(self,dates):
        """Return either 'all' or a 1D np.ndarray of datetime64[D]."""
        if dates is None or (isinstance(dates, str) and dates.lower() == "all"):
            return "all"
        # single date as str or datetime64
        if isinstance(dates, (str, np.datetime64)):
            return np.atleast_1d(np.array(dates, dtype="datetime64[D]"))
        # iterable of dates
        arr = np.array(dates)
        # handle empty gracefully
        if arr.size == 0:
            return np.array([], dtype="datetime64[D]")
        return np.array(arr, dtype="datetime64[D]")


    def _mask_price_history(self, price_history: np.ndarray, dates) -> tuple[np.ndarray, np.ndarray]:
        """
        price_history shape (n, 2) with [date, price]
        dates can be 'all', None, str, datetime64, or array-like of either
        returns (dates_vec, prices_vec) masked and aligned
        """
        ph_dates = price_history[:, 0].astype("datetime64[D]")
        ph_prices = price_history[:, 1].astype(float)

        want = self._coerce_dates_arg(dates)
        if want == "all":
            return ph_dates, ph_prices
        if want.size == 0:
            # nothing requested
            return np.empty(0, dtype="datetime64[D]"), np.empty(0, dtype=float)

        mask = np.isin(ph_dates, want)
        return ph_dates[mask], ph_prices[mask]   
