from __future__ import annotations
import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from utils.greeks_computation_mixin import GreeksComputationMixin
from utils.options_portfolio_mixin import OptionPortfolioMixin
from utils.risk_engine_mixin import RiskEngineMixin
from utils.hedge_results import HedgeResults
from utils.market_objects import Stock, Option



@dataclass
class BlackScholesBacktest(GreeksComputationMixin, OptionPortfolioMixin, RiskEngineMixin):
    underlying: Stock
    risk_free_rate: float = 0.0
    fractional_share_precision: int = 0
    option_positions: list[Option] = field(default_factory=list)
    option_contract_size: int = 100
    days_in_year: float = 365.25 # Seen different conventions, like 252 for bDays, 365 for non leap, etc.
    results: HedgeResults = field(default_factory=HedgeResults)


    def run_daily_delta_hedge(self) -> None:
        if not len(self.option_positions):
            print("No options provided. Nothing to hedge!")
            return
        
        self._compute_net_option_info()
        self._compute_option_attribution()
        self._compute_underlying_hedge()


    def _compute_underlying_hedge(self,starting_cash = 0) -> None:
        deltas = self.results.option_info['Delta']
        required_underlying = -deltas.round(self.fractional_share_precision)


        day_over_day_changes = np.diff(required_underlying, prepend=0)
        price_paid = day_over_day_changes * self.results.option_info['Stock Price']
        position_value = required_underlying * self.results.option_info['Stock Price']

        prev_day_shares = required_underlying.shift(1).fillna(required_underlying.iloc[0]) 
        dS = np.diff(self.results.option_info["Stock Price"], prepend=self.results.option_info["Stock Price"][[0]])
        hedge_daily_pnl = dS * prev_day_shares
        realized_pnl = np.cumsum(hedge_daily_pnl)

        hedge_df = pd.DataFrame({
            "Date": self.results.option_info['Date'],
            "Stock Price": self.results.option_info['Stock Price'],
            "Req Pos Size": required_underlying,
            "Pos Size Change": day_over_day_changes,
            "Price Paid": price_paid,
            "Position Value": position_value,
            "Hedge Daily P&L": hedge_daily_pnl,
            "Realized P&L": realized_pnl,
        })

        self.results.underlying_positions = hedge_df


    def _compute_option_attribution(self):
        op_pnl_df = self.results.option_info.copy()


        real_dV = np.diff(op_pnl_df["Theoretical Price (V)"], axis=0, prepend=op_pnl_df["Theoretical Price (V)"][[0]])
        dS = np.diff(self.results.option_info["Stock Price"], prepend=self.results.option_info["Stock Price"][[0]])
        delta_component = op_pnl_df["Delta"].shift(1).fillna(op_pnl_df["Delta"].iloc[0]) * dS
        gamma_component = 0.5 * op_pnl_df["Gamma"].shift(1).fillna(op_pnl_df["Gamma"].iloc[0]) * np.pow(dS, 2)
        
        dates = op_pnl_df["Date"].to_numpy().astype("datetime64[D]")
        day_counts = dates.astype("int64")
        dt = np.diff(day_counts, prepend=day_counts[0]) / self.days_in_year
        theta_component = op_pnl_df["Theta"].shift(1).fillna(op_pnl_df["Theta"].iloc[0]) * dt

        attributed_dV = delta_component + gamma_component + theta_component
        residual = real_dV - attributed_dV


        op_pnl_df["dS"] = dS
        op_pnl_df["Real dV"] = real_dV
        op_pnl_df["Delta Component"] = delta_component
        op_pnl_df["Gamma Component"] = gamma_component
        op_pnl_df["Theta Component"] = theta_component
        op_pnl_df["Attributed dV"] = attributed_dV
        op_pnl_df["Residual"] = residual

        self.results.option_pnl_attribution = op_pnl_df[op_pnl_df.columns]

        op_pnl_df["Cumulative Delta P&L"] = np.cumsum(op_pnl_df["Delta Component"])
        op_pnl_df["Cumulative Gamma P&L"] = np.cumsum(op_pnl_df["Gamma Component"])
        op_pnl_df["Cumulative Theta P&L"] = np.cumsum(op_pnl_df["Theta Component"])
        op_pnl_df["Cumulative Residual P&L"] = np.cumsum(op_pnl_df["Residual"])
        op_pnl_df["Cumulative Attributed P&L"] = np.cumsum(op_pnl_df["Attributed dV"])
        op_pnl_df["Cumulative Option P&L"] = np.cumsum(op_pnl_df["Real dV"])
 

        self.results.option_pnl_attribution_cumulative = op_pnl_df


    def _compute_net_option_info(self, dates: np.ndarray | np.datetime64 | str = "all") -> pd.DataFrame:
        date_vec, S = self._mask_price_history(self.underlying.price_history, dates)

        X, maturity_vec, quantity_vec, is_calls = self.vectorize_options()    
        T = (maturity_vec - date_vec[:, None]).astype('timedelta64[D]').astype(float) / self.days_in_year  
 
        sig = self.underlying.volatility_annualized
        r = self.risk_free_rate
        q = self.underlying.dividend_yield
        cs = self.option_contract_size

        delta = self._delta(S, X, T, r, q, sig, quantity_vec, is_calls) * cs 
        gamma = self._gamma(S, X, T, r, q, sig, quantity_vec, is_calls) * cs
        theta = self._theta(S, X, T, r, q, sig, quantity_vec, is_calls) * cs
        
        theorical_price =  self._black_scholes_price(S, X, T, r, q, sig, quantity_vec, is_calls) * cs

        output_df = pd.DataFrame({
            "Date": date_vec,
            "Stock Price": S,
            "Delta": delta.sum(axis=1),
            "Gamma": gamma.sum(axis=1),
            "Theta": theta.sum(axis=1),
            "Theoretical Price (V)": theorical_price.sum(axis=1),
        })
        
        self.results.option_info = output_df





