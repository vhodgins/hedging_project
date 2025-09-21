from __future__ import annotations
from utils.market_objects import Stock
from utils.black_scholesback_test import BlackScholesBacktest
from utils.load_config import load_config

constants, np_data = load_config('./Marketinfo.xlsx')

def problem_1():

    test_underlying = Stock(
        dividend_yield=constants.get("dividend_yield"),
        volatility_annualized=constants.get("volatility_annualized"),
        price_history=np_data,
    )

    test_scenario = BlackScholesBacktest(
        underlying=test_underlying,
        risk_free_rate=constants.get("risk_free_rate", 0),
        fractional_share_precision=2,
    )

    test_scenario.open_option_position(
        strike=constants.get("strike"),
        maturity=constants.get("maturity"),
        quantity=1,
        is_call=False,
    )


    test_scenario.run_daily_delta_hedge()
    test_scenario.results.plot_attr_vs_hedge_lines()
    test_scenario.results.plot_attr_vs_option_and_residual()
    test_scenario.results.plot_residual_hist()

    return test_scenario

test_scenario = problem_1()


def problem_2(test_scenario: BlackScholesBacktest):

    test_scenario.gen_var_matrix(
        var_date="2024-12-31",
        horizons=[21, 252],
        percentiles=[0.95, 0.99],
        n_paths=100,
        print_results=True,
    )

problem_2(test_scenario)