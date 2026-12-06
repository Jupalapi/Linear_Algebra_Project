import os
import numpy as np
import pandas as pd

#Stocks
tickers_by_sector = {     
    "Tech":       ["AAPL","MSFT","NVDA","GOOGL","AMD"],
    "Banks":      ["JPM","GS","BAC","MS","WFC"],
    "Energy":     ["XOM","CVX","COP","SLB","OXY"],
    "Healthcare": ["JNJ","PFE","UNH","MRK","ABBV"],
    "Consumer":   ["KO","WMT","PG","MCD","COST"],
    "Utilities":  ["NEE","DUK","SO","D","AEP"],
}
stock_tickers = [ticker for sector_tickers in tickers_by_sector.values() for ticker in sector_tickers]

sector_of_ticker = {ticker: sector for sector, sector_tickers in tickers_by_sector.items() for ticker in sector_tickers}

market_ticker = "SPY"

PRICES_FILE = "prices.csv"
if os.path.exists(PRICES_FILE):
    daily_prices = pd.read_csv(PRICES_FILE, index_col=0, parse_dates=True)
else:
    import yfinance as yf
    daily_prices = yf.download(stock_tickers + [market_ticker], period="5y", auto_adjust=True)["Close"]
    daily_prices.to_csv(PRICES_FILE)

#Daily Returns
TRADING_DAYS_PER_YEAR = 252
daily_returns = daily_prices.pct_change().dropna()
stock_daily_returns = daily_returns[stock_tickers]
marker_daily_returns = daily_returns[market_ticker]

#Axes of risk-return space
annualized_return = stock_daily_returns.mean() * TRADING_DAYS_PER_YEAR
annualized_volatility = stock_daily_returns.std() * np.sqrt(TRADING_DAYS_PER_YEAR)
correlation_with_market  = stock_daily_returns.corrwith(marker_daily_returns)

#Data Matrix: one row per stock and columns = (return, volatility, correlation)
axis_names = ["return","volatility","correlation"]
stock_points = np.column_stack([annualized_return, annualized_volatility,correlation_with_market])

axis_means = stock_points.mean(axis = 0)
axis_standard_deviation = stock_points.std(axis = 0)
standardized_points = (stock_points - axis_means)/axis_standard_deviation

stock_table = pd.DataFrame(stock_points, index=stock_tickers, columns = axis_names)
stock_table["sector"] = stock_table.index.map(sector_of_ticker)
print(stock_table.round(3))

standardized_axis_names = ["return (z)", "volatility (z)", "correlation (z)"]
