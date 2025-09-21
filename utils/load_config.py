from __future__ import annotations
import pandas as pd
import numpy as np


def load_config(filepath: str) -> tuple[dict, np.ndarray]:
    raw_data = pd.read_excel(filepath)

    constants = {
        "strike" : raw_data.iloc[0,2],
        "maturity" : np.datetime64(raw_data.iloc[1,2]).astype("datetime64[D]"),
        "risk_free_rate" : raw_data.iloc[2,2],
        "dividend_yield" : raw_data.iloc[3,2],
        "volatility_annualized": raw_data.iloc[4,2],
    }
    print(f"Loaded constants: {constants}")

    np_data = raw_data[["Dates", "S"]].to_numpy(copy=False)
    print(f"Loaded {len(np_data)} rows of price data.\nStart date: {np_data[0,0]}, End Date: {np_data[-1, 0]}")
    
    return constants, np_data

if __name__=="__main__":
    constants, np_data = load_config('./Marketinfo.xlsx')
