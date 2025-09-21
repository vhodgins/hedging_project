from __future__ import annotations
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt



class HedgeResults:
    def plot_attr_vs_hedge_lines(self):
        option_df = self.option_pnl_attribution_cumulative
        stock_df = self.underlying_positions
        opt = option_df.set_index(pd.to_datetime(option_df["Date"]))
        stk = stock_df.set_index(pd.to_datetime(stock_df["Date"])).reindex(opt.index)

        cum_delta = opt["Cumulative Delta P&L"].astype(float)
        cum_gamma = opt["Cumulative Gamma P&L"].astype(float)
        cum_theta = opt["Cumulative Theta P&L"].astype(float)
        cum_option = opt["Cumulative Option P&L"].astype(float)
        

        stock_leg = stk["Realized P&L"].astype(float)


        # plot
        x = opt.index
        plt.figure(figsize=(11, 6))
        plt.plot(x, cum_delta, label="Cumulative Delta P&L", linestyle="--")
        plt.plot(x, cum_gamma, label="Cumulative Gamma P&L", linestyle="--")
        plt.plot(x, cum_theta, label="Cumulative Theta P&L", linestyle="--")
        plt.plot(x, cum_option, label="Cumulative Option P&L")
        plt.plot(x, stock_leg, label="Cumulative Underlying P&L")
        plt.plot(x, cum_option + stock_leg, label="Cumulative Hedge P&L (Option + Stock)", linewidth=3)
        plt.xlabel("Date")
        plt.ylabel("P&L")
        plt.title("Hedged Strategy P&L Components")
        plt.legend()
        plt.tight_layout()
        plt.show()


    def plot_attr_vs_option_and_residual(self):
        option_df = self.option_pnl_attribution_cumulative
        opt = option_df.set_index(pd.to_datetime(option_df["Date"]))

        # use provided column if present, otherwise build it from gamma+theta
        if "Cumulative Attributed P&L" in opt.columns:
            cum_attr = opt["Cumulative Attributed P&L"].astype(float)
        else:
            cum_attr = (opt["Cumulative Gamma P&L"].astype(float)
                        + opt["Cumulative Theta P&L"].astype(float))

        cum_option = opt["Cumulative Option P&L"].astype(float)
        cum_resid  = opt["Cumulative Residual P&L"].astype(float)

        x = opt.index
        plt.figure(figsize=(11, 5))
        plt.plot(x, cum_attr,  label="Cumulative Attributed P&L", linewidth=2)
        plt.plot(x, cum_option, label="Cumulative Option P&L")
        plt.plot(x, cum_resid,  label="Cumulative Residual P&L", linestyle="--")
        plt.xlabel("Date")
        plt.ylabel("P&L")
        plt.title("Option P&L vs Attributed and Residual")
        plt.legend()
        plt.tight_layout()



        plt.show()


    def plot_residual_hist(self, bins=100):
        resid = self.option_pnl_attribution_cumulative["Residual"].astype(float).to_numpy()
        m = float(np.mean(resid))
        s = float(np.std(resid, ddof=1))

        fig, ax = plt.subplots(figsize=(9, 5))
        ax.hist(resid, bins=bins)
        ax.set_xlabel("Residual (daily)")
        ax.set_ylabel("Count")
        ax.set_title("Residual distribution")
        ax.set_yscale("log")

        text = f"mean = {m:.4f}\nstdev = {s:.4f}"
        ax.text(0.02, 0.98, text, transform=ax.transAxes,
                va="top", ha="left",
                bbox=dict(facecolor="white", edgecolor="black", alpha=0.8))
        plt.tight_layout()
        plt.show()



        