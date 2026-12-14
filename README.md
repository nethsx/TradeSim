# TradeSim

**An Interactive Stock-Market Learning and Simulation Platform**

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)
![NiceGUI](https://img.shields.io/badge/NiceGUI-4.0+-16A085)
![SQLite](https://img.shields.io/badge/SQLite-Database-003B57?logo=sqlite&logoColor=white)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen)

TradeSim is a Python-based application designed to help beginners understand stock-market behaviour through interactive exploration and virtual trading.

It combines historical market replay, simulated order execution, portfolio management, Monte Carlo forecasting and prediction verification within a single platform.

The objective is to provide a practical learning environment where users can explore financial markets, experiment with trading strategies and understand risk without using real money.

---

## Introduction

![TradeSim Introduction](Screenshots/01-Introduction.png)

---

## Features

### Market Exploration

- Explore historical NSE market data and technical indicators.
- Navigate trading sessions using continuous market replay.
- Select a custom historical data acquisition end date.
- Explore RELIANCE, TCS, INFY and ADANIENT.
- Use NIFTY 50 as a market benchmark.

### Virtual Trading

- Practise buying and selling stocks using virtual funds.
- Simulate market, limit and stop-loss orders.
- Explore simulated order-book depth and liquidity.
- Examine transaction costs, slippage and price impact.
- Experiment with delivery and intraday trading.

### Portfolio Management

- Track virtual holdings and available funds.
- Monitor portfolio performance and profit or loss.
- Review transaction and order history.
- Examine portfolio-level risk statistics.
- Save and restore individual portfolios.

### Stock Prediction and Verification

- Generate opening and closing price forecasts using 10,000 Monte Carlo simulations.
- Select historical training periods and prediction dates.
- Visualise predicted prices with 90% simulation ranges.
- Compare predictions against actual market prices using yfinance.
- Calculate percentage errors and compare performance against a last-known-close baseline.
- Save and review prediction history and verification results.

### Monte Carlo Simulation and Risk Analysis

- Generate simulated market and portfolio outcomes.
- Compare Geometric Brownian Motion (GBM) and predictive Student-t approaches.
- Examine Value at Risk (VaR) and Conditional Value at Risk (CVaR).
- Estimate the probability of portfolio losses.
- Explore historical backtesting and forecast comparisons.

### User and Data Management

- User registration and authentication.
- Individual portfolios and persistent prediction history.
- Local database storage with hashed passwords.
- Restricted administrator dashboard for reviewing registered users and saved activity.

---

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Primary Interface | NiceGUI |
| Additional Interface | Streamlit |
| Frontend and Animations | JavaScript, HTML Canvas, CSS, Tailwind CSS |
| Data Processing | Pandas, NumPy |
| Visualisation | Plotly |
| Market Data | yfinance |
| Data Storage | SQLite, JSON, CSV |
| Statistical Modelling | Monte Carlo Simulation |
| Testing | pytest |

---

## Application Preview

### Dashboard Overview

Monitor market activity, portfolio performance and simulation controls from a central dashboard.

![Dashboard Overview](Screenshots/02-Overview.png)

### Stock Price Prediction

Generate opening and closing price forecasts with upper and lower simulation bounds using historical market data.

![Stock Prediction](Screenshots/07-StockPrediction.png)

### Prediction Verification

Compare predicted prices with actual market prices, evaluate percentage errors and examine prediction interval coverage.

![Prediction Verification](Screenshots/08-Verification.png)

### Additional Screenshots

<details>
<summary><b>Market Exploration</b></summary>

<br>

![Market Exploration](Screenshots/03-Market.png)

</details>

<details>
<summary><b>Virtual Trading</b></summary>

<br>

![Virtual Trading](Screenshots/04-Trading.png)

</details>

<details>
<summary><b>Portfolio Management</b></summary>

<br>

![Portfolio Management](Screenshots/05-Portfolio.png)

</details>

<details>
<summary><b>Monte Carlo Risk Forecast</b></summary>

<br>

![Risk Forecast](Screenshots/06-RiskForecast.png)

</details>

<details>
<summary><b>Comparison</b></summary>

<br>

![Comparison](Screenshots/09-Comparison.png)

</details>

---

## Project Structure

```text
TradeSim/
├── .streamlit/
├── data/
├── gui/
│   └── views/
├── Screenshots/
├── tests/
├── main_gui.py
├── app.py
├── data.py
├── engine.py
├── indicators.py
├── models.py
├── montecarlo.py
├── orderbook.py
├── style.py
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Getting Started

### Prerequisites

- Python 3.11 or newer
- pip
- Internet connection for market-data updates and prediction verification

### 1. Clone the Repository

```bash
git clone https://github.com/nethsx/TradeSim.git
cd TradeSim
```

Alternatively, download and extract the repository using **Code → Download ZIP**.

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

**Windows PowerShell**

```powershell
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS**

```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Run TradeSim

```bash
python main_gui.py
```

Open the local URL displayed in the terminal, typically:

```text
http://127.0.0.1:8080
```

If the default port is occupied, the application automatically selects another available port.

Create a new user account to access the dashboard. Keep the terminal running while using the application.

### Optional Streamlit Interface

```bash
python -m streamlit run app.py
```

The NiceGUI interface is the primary application and contains the latest features.

---

## Data Acquisition and Storage

TradeSim retrieves historical market data through the [yfinance](https://github.com/ranaroussi/yfinance) library.

Historical datasets are included in the repository. Users can refresh the data through the **Overview** or **Market** section by selecting a custom end date and clicking **Apply to simulation**.

The maximum selectable end date is restricted to six calendar days before the current date in India.

Actual opening and closing prices for completed trading sessions can be fetched separately through the **Verify prediction** feature.

User accounts, portfolios and prediction records are stored locally using SQLite and JSON. Personal user data and browser sessions are excluded from the repository.

---

## Running Tests

Install pytest and run the automated test suite.

```bash
python -m pip install pytest
python -m pytest -q tests
```

The test suite covers account handling, order execution, portfolio calculations, market-data validation, simulation continuity, forecasting and prediction verification.

**103 automated tests passed during project validation.**

---

## Limitations

- TradeSim is an educational simulation platform.
- It does not execute real stock-market transactions.
- The simulated order book is based on synthetic liquidity assumptions.
- Monte Carlo forecasts depend on historical statistical assumptions.
- Prediction ranges do not guarantee future prices or returns.
- A 90% simulation range does not imply 90% predictive accuracy.
- Historical verification does not guarantee future predictive performance.
- Market-data availability depends on Yahoo Finance.

---

## Project Purpose

TradeSim was developed as an academic software project to create an interactive learning environment for exploring financial markets, virtual trading, portfolio management and simulation-based risk analysis.

The project integrates concepts from probability, statistics, financial mathematics, data analysis and software engineering.

---

**Disclaimer:** TradeSim is intended for educational and research purposes only. It should not be used as the basis for real investment decisions.
