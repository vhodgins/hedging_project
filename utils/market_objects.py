from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
import random
import string


@dataclass
class Stock:
    dividend_yield: float
    volatility_annualized: float
    ticker: str = field(
        default_factory=lambda: "".join(
            random.choices(string.ascii_uppercase + string.digits, k=4)
        )
    )
    price_history: np.ndarray = field(
        default_factory=lambda: np.empty((0, 2)), repr=False
    )

    def __repr__(self):
        return f"Stock(ticker={self.ticker}, dividend_yield={self.dividend_yield}, volatility_annualized={self.volatility_annualized}, price_history_shape={self.price_history.shape})"


@dataclass
class Option:
    strike: float
    maturity: np.datetime64 | str
    underlying: Stock
    quantity: int = 1
    is_call: bool = True

    def __post_init__(self):
        if isinstance(self.maturity, str):
            self.maturity = np.datetime64(self.maturity)
        self.occ = f"{self.underlying.ticker}{self.maturity.astype('O').strftime('%Y%m%d')}{'C' if self.is_call else 'P'}{self.strike}"

    def __repr__(self):
        return f"Option(occ={self.occ}, quantity={self.quantity}, contract_size={self.contract_size})"
