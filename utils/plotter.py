from __future__ import annotations
import pandas as pd
import matplotlib.pyplot as plt

def plot_attr_vs_hedge_lines(option_df, stock_df, date_col="Date"):
    opt = option_df.set_index(pd.to_datetime(option_df[date_col]))
    stk = stock_df.set_index(pd.to_datetime(stock_df[date_col])).reindex(opt.index)

    cum_delta = opt["Cumulative Delta P&L"].astype(float)
    cum_gamma = opt["Cumulative Gamma P&L"].astype(float)
    cum_theta = opt["Cumulative Theta P&L"].astype(float)
    cum_option = opt["Cumulative Option P&L"].astype(float)
    

    stock_leg = stk["Realized P&L"].astype(float)
    stock_leg = stock_leg - stock_leg.iloc[0]


    # plot
    x = opt.index
    plt.figure(figsize=(11, 6))
    plt.plot(x, cum_delta, label="Cumulative Delta P&L", linestyle="--")
    plt.plot(x, cum_gamma, label="Cumulative Gamma P&L", linestyle="--")
    plt.plot(x, cum_theta, label="Cumulative Theta P&L", linestyle="--")
    plt.plot(x, cum_option, label="Cumulative Option P&L")
    plt.plot(x, stock_leg, label="Cumulative Underlying P&L")
    plt.plot(x, cum_option + stock_leg, label="Cumulative Hedge P&L", linewidth=3)
    plt.xlabel("Date")
    plt.ylabel("P&L")
    plt.title("Hedged P&L and attribution components")
    plt.legend()
    plt.tight_layout()
    plt.show()