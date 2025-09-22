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


    def monte_carlo_var(self, var_date: str, bday_horizon: int, percentile: float,
                        random_seed: int = -1, n_paths: int = 100):
        
        if random_seed == -1:
            random_seed = np.random.randint(0, 100000)
        rng = np.random.default_rng(random_seed)

        op_pnl_attr = self.results.option_pnl_attribution_cumulative
        var_date_data = op_pnl_attr[op_pnl_attr["Date"] == var_date]
        V0 = float(var_date_data["Theoretical Price (V)"].iloc[0])

        spot = float(var_date_data["Stock Price"].iloc[0])
        H = self._h_years(var_date, bday_horizon)

        sigma = self.underlying.volatility_annualized
        Z = rng.standard_normal(n_paths)
        S_h = spot * np.exp(-0.5 * sigma * sigma * H + sigma * np.sqrt(H) * Z)

        # vectorize over all options
        start = np.datetime64(pd.to_datetime(var_date).date())

        K_vec, maturity_vec, qty_vec, is_calls_vec = self.vectorize_options()
        
        # pricing using maturity - (today + H ) days 
        T = ((maturity_vec - start).astype("timedelta64[D]").astype(float) / self.days_in_year) - H

        # scale quantities by contract size to match V0
        qty_vec = qty_vec.astype(float) * float(self.option_contract_size)
        is_calls_vec = is_calls_vec.astype(bool)

        # earlier pricing formula can be used here
        V_h_mat = self._black_scholes_price(
            S=S_h,                 
            X=K_vec,               
            T=T,         
            r=0.0, q=0.0,
            sigma=sigma,
            quantity_vec=qty_vec,
            is_calls=is_calls_vec,
        )                          

        V_h_port = V_h_mat.sum(axis=1)
        pnl_paths = V_h_port - V0
        var = -np.quantile(pnl_paths, 1 - percentile)
        return float(var)
    

    def gen_var_matrix(self, var_date:str, horizons: list[int], percentiles: list[float], n_paths: int, print_results=False, random_seed:int = -1) -> pd.DataFrame:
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
                    "VaR": float(self.monte_carlo_var(var_date=var_date, bday_horizon=h, percentile=p, n_paths=n_paths, random_seed=random_seed)),
                })

        df = pd.DataFrame(rows)

        tbl = df.pivot_table(index="Method", columns=["Bdays", "Percentile"], values="VaR")

        desired_cols = pd.MultiIndex.from_product([[21, 252], [0.95, 0.99]])
        tbl = tbl.reindex(columns=desired_cols)
        tbl.columns = [f"{b}d p{int(p*100)}" for b, p in tbl.columns]

        if print_results:
            op_pnl_attr = self.results.option_pnl_attribution_cumulative
            var_date_data = op_pnl_attr[op_pnl_attr["Date"] == var_date]
            V0 = float(var_date_data["Theoretical Price (V)"].iloc[0])
            print(f"Option Value at {var_date}: {round(V0,2)}\nVar Table:")
            print(tbl.round(2).to_string())


        return tbl
    

    def _h_years(self, var_date: str, bday_horizon: int) -> float:
        start_ts = pd.to_datetime(var_date)

        # add business days directly
        horizon_ts = start_ts + pd.offsets.BDay(bday_horizon)

        # total calendar days between the two
        cal_days = (horizon_ts - start_ts).days

        H = cal_days / self.days_in_year

        # print(var_date, pd.to_datetime(horizon_ts).date(), H)

        return H