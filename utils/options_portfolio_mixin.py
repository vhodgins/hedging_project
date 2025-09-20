from __future__ import annotations
from utils.market_objects import Option, Stock
import numpy as np


class OptionPortfolioMixin:

    def open_option_position(
        self,
        strike: int,
        maturity: str,
        underlying: Stock,
        quantity: int = 1,
        is_call: bool = True,
    ) -> Option:
        option = Option(
            strike=strike,
            maturity=maturity,
            underlying=underlying,
            quantity=quantity,
            is_call=is_call,
        )
        self.option_positions.append(option)
        return option

    def vectorize_options(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        options = self.option_positions
        strikes = np.array([option.strike for option in options]).astype(float)
        maturities = np.array([option.maturity for option in options]).astype(
            "datetime64[D]"
        )
        quantities = np.array([option.quantity for option in options]).astype(int)
        is_calls = np.array([1 if option.is_call else 0 for option in options]).astype(
            int
        )
        return strikes, maturities, quantities, is_calls