import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
from io import BytesIO
from plotly.subplots import make_subplots
import plotly.graph_objects as go
from datetime import datetime
import plotly.express as px
import matplotlib.pyplot as plt

# Define sectors and sample companies
sectors = {
    "Technology": ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA"],
    "Healthcare": ["JNJ", "PFE", "MRK", "ABT", "UNH"],
    "Finance": ["JPM", "BAC", "WFC", "C", "GS"],
    "Consumer Discretionary": ["TSLA", "MCD", "NKE", "AMZN", "HD"],
    "Energy": ["XOM", "CVX", "BP", "SLB", "OXY"],
}

# Function to download DataFrame as an Excel file


def download_excel(dataframe):
    output = BytesIO()
    with pd.ExcelWriter(output, engine='xlsxwriter') as writer:
        dataframe.to_excel(writer, index=False)
    output.seek(0)
    return output

# Function to fetch stock data


def fetch_data(tickers, start_date):
    # Always set end date as current date
    end_date = datetime.now().strftime("%Y-%m-%d")
    data = yf.download(tickers, start=start_date, end=end_date)['Adj Close']
    if isinstance(data, pd.Series):  # Check if the result is a Series
        # Convert it to a DataFrame with the ticker as the column name
        data = data.to_frame(tickers)
    return data


def calculate_indicators(data, strategy):
    indicators = pd.DataFrame(index=data.index)
    # DataFrame to store all intermediate values for Excel
    results = pd.DataFrame(index=data.index)

    if "RSI" in strategy:
        delta = data.diff()
        gain = delta.where(delta > 0, 0)
        loss = -delta.where(delta < 0, 0)

        avg_gain = gain.rolling(window=14).mean()
        avg_loss = loss.rolling(window=14).mean()

        rs = avg_gain / avg_loss
        rsi = 100 - (100 / (1 + rs))

        results["Close"] = data
        results["Gain"] = gain
        results["Loss"] = loss
        results["Avg Gain"] = avg_gain
        results["Avg Loss"] = avg_loss
        results["RS"] = rs
        results["14 Day RSI"] = rsi

        # Keep only the final RSI in indicators for plotting
        indicators["RSI"] = rsi

    if "MACD" in strategy:
        short_ema = data.ewm(span=12, adjust=False).mean()
        long_ema = data.ewm(span=26, adjust=False).mean()
        macd = short_ema - long_ema
        signal_line = macd.ewm(span=9, adjust=False).mean()

        results["Close"] = data
        results["12 Day EMA"] = short_ema
        results["26 Day EMA"] = long_ema
        results["MACD"] = macd
        results["Signal Line"] = signal_line

        # Keep only the MACD and Signal Line in indicators for plotting
        indicators["MACD"] = macd
        indicators["Signal Line"] = signal_line

    if "Bollinger Bands" in strategy:
        rolling_mean = data.rolling(window=20).mean()
        rolling_std = data.rolling(window=20).std()
        upper_band = rolling_mean + (rolling_std * 2)
        lower_band = rolling_mean - (rolling_std * 2)

        results["Close"] = data
        results["20 Day MA"] = rolling_mean
        results["Std Dev"] = rolling_std
        results["Upper Band"] = upper_band
        results["Lower Band"] = lower_band

        # Keep only the final bands in indicators for plotting
        indicators["Upper Band"] = upper_band
        indicators["Lower Band"] = lower_band

    return indicators, results


def calculate_returns_and_risk(data):
    returns = data.pct_change().dropna()
    expected_returns = returns.mean() * 252
    risks = returns.std() * np.sqrt(252)
    sharpe_ratios = expected_returns / risks
    return expected_returns, risks, sharpe_ratios


def manage_portfolio(selected_stocks, investment_amount, start_date):
    if not selected_stocks:
        return {}
    data = fetch_data(" ".join(selected_stocks), start_date)
    expected_returns, risks, sharpe_ratios = calculate_returns_and_risk(data)
    total_sharpe = sharpe_ratios.sum()
    allocations = {stock: (
        sharpe_ratios[stock] / total_sharpe) * investment_amount for stock in selected_stocks}
    return allocations


def compute_rsi(data, window=14):
    delta = data['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()

    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    return rsi

# Function to compute MACD


def compute_macd(data, slow=26, fast=12, signal=9):
    exp1 = data['Close'].ewm(span=fast, adjust=False).mean()
    exp2 = data['Close'].ewm(span=slow, adjust=False).mean()
    macd = exp1 - exp2
    signal_line = macd.ewm(span=signal, adjust=False).mean()
    return macd, signal_line

# Function to compute Bollinger Bands


def compute_bollinger_bands(data, window=20, num_std_dev=2):
    rolling_mean = data['Close'].rolling(window).mean()
    rolling_std = data['Close'].rolling(window).std()
    upper_band = rolling_mean + (rolling_std * num_std_dev)
    lower_band = rolling_mean - (rolling_std * num_std_dev)
    return upper_band, lower_band


def backtest_macd(data, slow=26, fast=12, signal=9):
    macd, signal_line = compute_macd(data, slow, fast, signal)
    data['MACD'] = macd
    data['Signal_Line'] = signal_line

    signals = pd.DataFrame(index=data.index)
    signals['Price'] = data['Close']
    signals['MACD'] = data['MACD']
    signals['Signal_Line'] = data['Signal_Line']
    signals['Signal'] = 0

    signals['Signal'] = np.where(
        signals['MACD'] > signals['Signal_Line'], 1, 0)
    signals['Signal'] = np.where(
        signals['MACD'] < signals['Signal_Line'], -1, signals['Signal'])
    signals['Position'] = signals['Signal'].shift(1)
    signals['Returns'] = data['Close'].pct_change() * signals['Position']
    signals['Cumulative_Returns'] = (1 + signals['Returns']).cumprod() - 1

    return signals

# Backtest function for Bollinger Bands strategy


def backtest_bollinger(data, window=20, num_std_dev=2):
    upper_band, lower_band = compute_bollinger_bands(data, window, num_std_dev)
    data['Upper_Band'] = upper_band
    data['Lower_Band'] = lower_band

    signals = pd.DataFrame(index=data.index)
    signals['Price'] = data['Close']
    signals['Upper_Band'] = data['Upper_Band']
    signals['Lower_Band'] = data['Lower_Band']
    signals['Signal'] = 0

    signals['Signal'] = np.where(
        data['Close'] < signals['Lower_Band'], 1, 0)  # Buy
    signals['Signal'] = np.where(
        data['Close'] > signals['Upper_Band'], -1, signals['Signal'])  # Sell
    signals['Position'] = signals['Signal'].shift(1)
    signals['Returns'] = data['Close'].pct_change() * signals['Position']
    signals['Cumulative_Returns'] = (1 + signals['Returns']).cumprod() - 1

    return signals

# Backtest function for RSI strategy


def backtest_rsi(data, rsi_window=14, buy_threshold=30, sell_threshold=70):
    data['RSI'] = compute_rsi(data, window=rsi_window)

    signals = pd.DataFrame(index=data.index)
    signals['Price'] = data['Close']
    signals['RSI'] = data['RSI']
    signals['Signal'] = 0

    signals['Signal'] = np.where(signals['RSI'] < buy_threshold, 1, 0)
    signals['Signal'] = np.where(
        signals['RSI'] > sell_threshold, -1, signals['Signal'])
    signals['Position'] = signals['Signal'].shift(1)
    signals['Returns'] = data['Close'].pct_change() * signals['Position']
    signals['Cumulative_Returns'] = (1 + signals['Returns']).cumprod() - 1

    return signals


def plot_signals(data, indicators, strategies, stock_name):
    if not strategies:
        st.warning("Please select at least one strategy to display the chart.")
        return

    num_rows = len(strategies)
    fig = make_subplots(rows=num_rows, cols=1, subplot_titles=[
                        f"{stock_name} {strat}" for strat in strategies])

    row = 1  # Track the row for each strategy

    if "Bollinger Bands" in strategies:
        fig.add_trace(go.Scatter(x=data.index, y=indicators['Upper Band'], mode='lines', name='Upper Band', line=dict(
            color='blue')), row=row, col=1)
        fig.add_trace(go.Scatter(x=data.index, y=indicators['Lower Band'], mode='lines', name='Lower Band', line=dict(
            color='orange')), row=row, col=1)
        row += 1
    if "RSI" in strategies:
        fig.add_trace(go.Scatter(x=data.index, y=indicators['RSI'], mode='lines', name='RSI', line=dict(
            color='purple')), row=row, col=1)
        fig.add_hline(y=30, line_color='green',
                      line_dash='dash', name='Buy Threshold')
        fig.add_hline(y=70, line_color='red',
                      line_dash='dash', name='Sell Threshold')
        row += 1
    if "MACD" in strategies:
        fig.add_trace(go.Scatter(x=data.index, y=indicators['MACD'], mode='lines', name='MACD', line=dict(
            color='blue')), row=row, col=1)
        fig.add_trace(go.Scatter(x=data.index, y=indicators['Signal Line'], mode='lines', name='Signal Line', line=dict(
            color='red')), row=row, col=1)

    fig.update_layout(title=f'{stock_name} Indicators', xaxis_title='Date')
    st.plotly_chart(fig)


def analyze_sector_impact(sector, start_date):
    sector_tickers = " ".join(sectors[sector])
    nifty_ticker = "^NSEI"  # Nifty 50 ticker symbol

    sector_data = fetch_data(sector_tickers, start_date)
    nifty_data = fetch_data(nifty_ticker, start_date)

    if nifty_data.empty:
        st.error(
            "Nifty 50 data could not be fetched. Please check the ticker symbol or your internet connection.")
        return

    if isinstance(nifty_data, pd.Series):
        nifty_data = nifty_data.to_frame(name=nifty_ticker)

    sector_returns = sector_data.pct_change().mean(axis=1)
    nifty_returns = nifty_data.pct_change().rename(
        columns={nifty_ticker: 'Nifty 50 Returns'})

    combined_data = pd.DataFrame({
        'Sector Returns': sector_returns,
        'Nifty 50 Returns': nifty_returns['Nifty 50 Returns']
    }).dropna()

    correlation = combined_data.corr().iloc[0, 1]

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=combined_data.index,
                  y=combined_data['Sector Returns'], mode='lines', name=sector))
    fig.add_trace(go.Scatter(x=combined_data.index,
                  y=combined_data['Nifty 50 Returns'], mode='lines', name='Nifty 50'))
    fig.update_layout(title=f"Performance of {sector} Sector vs Nifty 50",
                      xaxis_title='Date',
                      yaxis_title='Returns')

    st.plotly_chart(fig)
    st.write(
        f"Correlation between {sector} sector and Nifty 50: {correlation:.2f}")


def main():
    st.sidebar.title("Navigation")
    page = st.sidebar.selectbox("Go to", ["Compare Sectors", "Stock Analysis",
                                "Portfolio Management", "Sector Impact Analysis", "Backtest Results"])

    start_date = st.date_input(
        "Select start date for stock data", value=datetime(2020, 1, 1))

    if page == "Compare Sectors":
        st.title("Compare Two Sectors")
        sector1 = st.selectbox("Select Sector 1", list(sectors.keys()))
        sector2 = st.selectbox(
            "Select Sector 2", list(sectors.keys()), index=1)

        if sector1 and sector2:
            data1 = fetch_data(" ".join(sectors[sector1]), start_date).mean(
                axis=1).rename(sector1)
            data2 = fetch_data(" ".join(sectors[sector2]), start_date).mean(
                axis=1).rename(sector2)
            combined_data = pd.concat([data1, data2], axis=1)
            st.line_chart(combined_data)

            performance1 = data1.pct_change().dropna().mean() * 252
            performance2 = data2.pct_change().dropna().mean() * 252
            st.write(
                f"Annualized Returns:\n {sector1}: {performance1:.2%}\n {sector2}: {performance2:.2%}")
        else:
            st.write("Please select both sectors to compare.")

    elif page == "Stock Analysis":
        st.title("Stock Analysis")
        selected_sector = st.selectbox(
            "Choose a Sector for Stock Analysis", list(sectors.keys()))
        selected_stocks = sectors[selected_sector]
        stock_selection = st.multiselect(
            "Select Stocks from the Sector", selected_stocks)

        if not stock_selection:
            st.warning("Please select at least one stock from the sector.")
        else:
            strategies = st.multiselect("Select Strategies to Apply", [
                                        "RSI", "MACD", "Bollinger Bands"])
            data = fetch_data(" ".join(stock_selection), start_date)

            for stock in stock_selection:
                stock_data = data[stock].to_frame(name='Close')
                indicators, detailed_results = calculate_indicators(
                    stock_data['Close'], strategies)
                plot_signals(stock_data, indicators, strategies,
                             stock)  # Pass the whole DataFrame

    elif page == "Portfolio Management":
        st.title("Portfolio Management")
        selected_sector = st.selectbox(
            "Choose Sector for Portfolio Management", list(sectors.keys()))
        selected_stocks = st.multiselect(
            "Select Stocks for Portfolio", sectors[selected_sector])

        if selected_stocks:
            investment_amount = st.number_input(
                "Enter Investment Amount", min_value=100.0, step=100.0)
            allocations = manage_portfolio(
                selected_stocks, investment_amount, start_date)

            if allocations:
                st.write("Portfolio Allocation:")
                st.write(pd.DataFrame.from_dict(
                    allocations, orient='index', columns=['Investment Amount']))

                fig = px.pie(
                    names=list(allocations.keys()),
                    values=list(allocations.values()),
                    title="Portfolio Allocation",
                    labels={'label': 'Stock', 'value': 'Investment Amount'}
                )
                st.plotly_chart(fig)

    elif page == "Sector Impact Analysis":
        st.title("Sector Impact Analysis on Nifty 50")
        selected_sector = st.selectbox("Select a Sector", list(sectors.keys()))

        if st.button("Analyze"):
            analyze_sector_impact(selected_sector, start_date)

    elif page == "Backtest Results":
        # Streamlit User Interface
        st.title("Multi-Strategy Trading Backtesting App")

        # Input for stock symbol
        stock_symbol = st.text_input(
            "Enter Stock Symbol (e.g., AAPL, MSFT)", value="AAPL")

        end_date = st.date_input("End Date", value=datetime.now())

        # Strategy selection and parameters
        strategy = st.selectbox("Select Trading Strategy", [
                                "RSI", "MACD", "Bollinger Bands"])

        # Investment Amount
        initial_investment = 10000  # Initial investment of 10,000

        if strategy == "RSI":
            rsi_window = st.number_input(
                "RSI Window (e.g., 14)", min_value=1, value=14)
            buy_threshold = st.slider("Buy Threshold", 0, 100, 30)
            sell_threshold = st.slider("Sell Threshold", 0, 100, 70)

        if strategy == "MACD":
            macd_slow = st.number_input(
                "MACD Slow Period (e.g., 26)", min_value=1, value=26)
            macd_fast = st.number_input(
                "MACD Fast Period (e.g., 12)", min_value=1, value=12)
            macd_signal = st.number_input(
                "MACD Signal Line (e.g., 9)", min_value=1, value=9)

        if strategy == "Bollinger Bands":
            bb_window = st.number_input(
                "Bollinger Bands Window (e.g., 20)", min_value=1, value=20)
            bb_std_dev = st.number_input(
                "Standard Deviation Multiplier", min_value=1, value=2)

        if st.button("Run Backtest"):
            # Fetch historical data using yfinance
            data = yf.download(stock_symbol, start=start_date, end=end_date)

            if not data.empty:
                if strategy == "RSI":
                    results = backtest_rsi(
                        data, rsi_window, buy_threshold, sell_threshold)
                elif strategy == "MACD":
                    # Call the MACD backtest function
                    results = backtest_macd(
                        data, macd_slow, macd_fast, macd_signal)
                elif strategy == "Bollinger Bands":
                    # Call the Bollinger Bands backtest function
                    results = backtest_bollinger(data, bb_window, bb_std_dev)

                # Display results
                st.subheader("Backtest Results")
                st.write(results[['Price', 'Cumulative_Returns']])

                # Calculate final portfolio value
                final_value = initial_investment * \
                    (1 + results['Cumulative_Returns'].iloc[-1])
                profit_loss = final_value - initial_investment

                # Show final value and profit/loss
                st.write(f"Initial Investment: ${initial_investment}")
                st.write(f"Final Portfolio Value: ${final_value:.2f}")
                st.write(f"Profit/Loss: ${profit_loss:.2f}")

                # Plotting cumulative returns
                st.subheader("Cumulative Returns Plot")
                fig_cumulative = go.Figure()

                fig_cumulative.add_trace(go.Scatter(x=results.index,
                                                    y=results['Cumulative_Returns'],
                                                    mode='lines',
                                                    name='Cumulative Returns',
                                                    line=dict(color='blue')))

                fig_cumulative.update_layout(title=f'Cumulative Returns for {stock_symbol} Using {strategy} Over Time',
                                             xaxis_title='Date',
                                             yaxis_title='Cumulative Returns')

                st.plotly_chart(fig_cumulative)

                # Additional plots based on selected strategy
                if strategy == "RSI":
                    st.subheader("RSI Plot")
                    fig_rsi = go.Figure()

                    fig_rsi.add_trace(go.Scatter(x=results.index,
                                                 y=results['RSI'],
                                                 mode='lines',
                                                 name='RSI',
                                                 line=dict(color='purple')))

                    fig_rsi.add_hline(
                        y=buy_threshold, line_color='green', line_dash='dash', name='Buy Threshold')
                    fig_rsi.add_hline(
                        y=sell_threshold, line_color='red', line_dash='dash', name='Sell Threshold')

                    fig_rsi.update_layout(title=f'RSI for {stock_symbol}',
                                          xaxis_title='Date',
                                          yaxis_title='RSI')

                    st.plotly_chart(fig_rsi)

                elif strategy == "MACD":
                    st.subheader("MACD Plot")
                    fig_macd = go.Figure()

                    fig_macd.add_trace(go.Scatter(x=results.index,
                                                  y=results['MACD'],
                                                  mode='lines',
                                                  name='MACD',
                                                  line=dict(color='blue')))

                    fig_macd.add_trace(go.Scatter(x=results.index,
                                                  y=results['Signal_Line'],
                                                  mode='lines',
                                                  name='Signal Line',
                                                  line=dict(color='orange')))

                    fig_macd.update_layout(title=f'MACD for {stock_symbol}',
                                           xaxis_title='Date',
                                           yaxis_title='MACD')

                    st.plotly_chart(fig_macd)

                elif strategy == "Bollinger Bands":
                    st.subheader("Bollinger Bands Plot")
                    fig_bollinger = go.Figure()

                    fig_bollinger.add_trace(go.Scatter(x=results.index,
                                                       y=results['Price'],
                                                       mode='lines',
                                                       name='Price',
                                                       line=dict(color='blue')))

                    fig_bollinger.add_trace(go.Scatter(x=results.index,
                                                       y=results['Upper_Band'],
                                                       mode='lines',
                                                       name='Upper Band',
                                                       line=dict(color='red', dash='dash')))

                    fig_bollinger.add_trace(go.Scatter(x=results.index,
                                                       y=results['Lower_Band'],
                                                       mode='lines',
                                                       name='Lower Band',
                                                       line=dict(color='green', dash='dash')))

                    fig_bollinger.update_layout(title=f'Bollinger Bands for {stock_symbol}',
                                                xaxis_title='Date',
                                                yaxis_title='Price')

                    st.plotly_chart(fig_bollinger)

            else:
                st.error(
                    "No data found for the specified stock symbol and date range.")


if __name__ == "__main__":
    main()
