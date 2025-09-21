from __future__ import annotations
import pandas as pd
import numpy as np
from scipy.stats import norm

class RiskEngineMixin:
    def delta_normal_var(self, var_date: str, bday_horizon: int, percentile: float) -> np.float64:
        op_pnl_attr = self.results.option_pnl_attribution_cumulative
    
        var_date_data = op_pnl_attr[op_pnl_attr["Date"]==var_date]

        delta = abs(var_date_data["Delta"].iloc[0])
        spot = var_date_data["Stock Price"].iloc[0]
        H = self._h_years(var_date, bday_horizon) 
        vol_over_horizon = self.underlying.volatility_annualized * np.sqrt(H)
        z_score = norm.ppf(percentile)

        var = z_score * delta * spot * vol_over_horizon

        return var


    def monte_carlo_var(self, var_date: str, bday_horizon: int, percentile: float, random_seed:int = 42, n_paths:int = 100):
        rng = np.random.default_rng(random_seed)
        
        op_pnl_attr = self.results.option_pnl_attribution_cumulative
        var_date_data = op_pnl_attr[op_pnl_attr["Date"]==var_date]
        V0 = var_date_data["Theoretical Price (V)"]
        option = self.option_positions[0]

        spot = op_pnl_attr[op_pnl_attr["Date"]==var_date]["Stock Price"].iloc[0]

        H = self._h_years(var_date, bday_horizon) 

        sigma = self.underlying.volatility_annualized
        Z = rng.standard_normal(n_paths)

        S_h = spot * np.exp(-0.5 * sigma * sigma * H + sigma * np.sqrt(H) * Z)

        start_T = np.datetime64(pd.to_datetime(var_date).date())
        T0 = (np.datetime64(option.maturity) - start_T).astype('timedelta64[D]').astype(float) / self.days_in_year
        T_after = max(T0 - H, 0.0)

        S_mat = S_h.reshape(-1, 1)
        K_mat = np.full((n_paths, 1), float(option.strike))
        T_mat = np.full((n_paths, 1), float(T_after))
        qty_vec = np.array([option.quantity], dtype=float)
        is_calls_vec = np.array([option.is_call], dtype=bool)

        sigma_annual = self.underlying.volatility_annualized

        V_h_mat = self._black_scholes_price(
            S=S_mat,
            X=K_mat,
            T=T_mat,
            r=0.0,
            q=0.0,
            sigma=sigma_annual,
            quantity_vec=qty_vec,
            is_calls=is_calls_vec,
        )
        V_h = V_h_mat[:, 0]

        pnl_paths = V_h - float(V0.iloc[0])
        var = -np.quantile(pnl_paths, 1-percentile)
        
        return var
    

    def gen_var_matrix(self, var_date:str, horizons: list[int], percentiles: list[float], n_paths: int, print_results=False) -> pd.DataFrame:
        rows = []
        for h in horizons:
            for p in percentiles:
                rows.append({
                    "Method": "Delta Normal",
                    "Bdays": h,
                    "Percentile": p,
                    "VaR": float(self.delta_normal_var(var_date=var_date, bday_horizon=h, percentile=p)),
                })
                rows.append({
                    "Method": "Monte Carlo",
                    "Bdays": h,
                    "Percentile": p,
                    "VaR": float(self.monte_carlo_var(var_date=var_date, bday_horizon=h, percentile=p, n_paths=n_paths)),
                })

        df = pd.DataFrame(rows)

        tbl = df.pivot_table(index="Method", columns=["Bdays", "Percentile"], values="VaR")

        desired_cols = pd.MultiIndex.from_product([[21, 252], [0.95, 0.99]])
        tbl = tbl.reindex(columns=desired_cols)
        tbl.columns = [f"{b}d p{int(p*100)}" for b, p in tbl.columns]

        if print_results:
            print(tbl.round(2).to_string())


        return tbl
    

    def _h_years(self, var_date: str, bday_horizon: int) -> float:
        start = np.datetime64(pd.to_datetime(var_date).date())
        end   = np.busday_offset(start, bday_horizon, roll='forward')
        cal_days = (end - start).astype('timedelta64[D]').astype(float)
        return cal_days / self.days_in_year