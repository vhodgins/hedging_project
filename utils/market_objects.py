from __future__ import annotations
from dataclasses import dataclass, field
from collections import defaultdict
import numpy as np
from utils.greeks_computation_mixin import GreeksComputationMixin
import random
import string


@dataclass
class MarketInfo:
    stocks: defaultdict[str] = field(default_factory=lambda: defaultdict(str), repr=False)

    def add_stock(self, stock: Stock) -> None:
        self.stocks[stock.ticker] = stock
        
    def get_stock(self, ticker: str) -> Stock | None:
        return self.stocks.get(ticker, None)

@dataclass
class Stock:
    dividend_yield: float
    volatility_annualized: float
    ticker: str = field(default_factory=lambda: ''.join(random.choices(string.ascii_uppercase + string.digits, k=4)))
    price_history: np.ndarray = field(default_factory=lambda: np.empty((0, 2)), repr=False)

    def __repr__(self):
        return f"Stock(ticker={self.ticker}, dividend_yield={self.dividend_yield}, volatility_annualized={self.volatility_annualized}, price_history_shape={self.price_history.shape})"


@dataclass
class Option:
    strike: float
    maturity: np.datetime64 | str
    underlying: Stock
    quantity: int = 1
    is_call: bool = True
    contract_size: int = 100
    
    def __post_init__(self):
        if isinstance(self.maturity, str):
            self.maturity = np.datetime64(self.maturity)
        self.occ = f"{self.underlying.ticker}{self.maturity.astype("O").strftime("%Y%m%d")}{'C' if self.is_call else 'P'}{self.strike}"

    def __repr__(self):
        return f"Option(occ={self.occ}, quantity={self.quantity}, contract_size={self.contract_size})"


@dataclass
class Portfolio:
    risk_free_rate: float
    cash: float = 0.0
    stock_positions : defaultdict[str, int] = field(default_factory=lambda: defaultdict(int))
    option_positions: defaultdict[str, list[Option]] = field(default_factory=lambda: defaultdict(list[Option]))
    
    def open_option_position(self, strike: int, maturity: str, underlying: Stock, quantity: int = 1, price_paid: float = 0, is_call: bool = True) -> None:
        option = Option(strike=strike, maturity=maturity, underlying=underlying, quantity=quantity, is_call=is_call)
        self.option_positions[underlying.ticker].append(option)
        self.cash -= price_paid
        
    def buy_stock(self, stock: Stock, quantity: int, price: float) -> None:
        self.stock_positions[stock.ticker] += quantity
        self.cash -= quantity * price

    def sell_stock(self, stock: Stock, quantity: int, price: float) -> None:
        self.stock_positions[stock.ticker] -= quantity
        self.cash += quantity * price
    
    def vectorize_options(self, stock_ticker) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        options = self.option_positions[stock_ticker]
        strikes = np.array([option.strike for option in options]).astype(float)
        maturities = np.array([option.maturity for option in options]).astype('datetime64[D]')
        quantities = np.array([option.quantity for option in options]).astype(int)
        is_calls = np.array([1 if option.is_call else 0 for option in options]).astype(int)
        return strikes, maturities, quantities, is_calls

