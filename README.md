
# TradeSim

**An Interactive Stock-Market Learning and Simulation Platform**

TradeSim is a Python-based application designed to help beginners understand stock-market behaviour through interactive exploration and virtual trading.

It combines historical market replay, simulated order execution, portfolio management, Monte Carlo forecasting and prediction verification in one platform.

The objective is to provide a practical environment where users can explore financial markets, experiment with trading strategies and understand risk without using real money.

---

## Introduction

![TradeSim Introduction](assets/screenshots/01-introduction.png)

## Features

### 1. Market Exploration
- Explore historical NSE market data.
- View stock-price movements and technical indicators.
- Navigate historical market sessions using market replay.
- Explore stocks such as RELIANCE, TCS, INFY and ADANIENT.
- Use NIFTY 50 as a market benchmark.

### 2. Virtual Trading
- Practise buying and selling using virtual funds.
- Simulate market and limit orders.
- Explore order-book depth and liquidity.
- Examine transaction costs, slippage and order execution.
- Experiment with different market conditions.

### 3. Portfolio Management
- Track virtual holdings and available funds.
- Monitor portfolio performance.
- Review transaction history.
- Examine portfolio-level risk statistics.

### 4. Stock Prediction and Verification
- Generate simulated opening- and closing-price forecasts.
- View forecasts with 90% simulation ranges.
- Save generated predictions.
- Compare forecasts against actual prices after the trading session.
- Review prediction verification results.

### 5. Monte Carlo Simulation and Risk Analysis
- Generate simulated market and portfolio outcomes.
- Compare Gaussian GBM and predictive Student-t approaches.
- Examine Value at Risk (VaR).
- Examine Conditional Value at Risk (CVaR).
- Explore backtesting and forecast comparisons.

---

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Primary Interface | NiceGUI |
| Additional Interface | Streamlit |
| Data Processing | Pandas, NumPy |
| Visualisation | Plotly |
| Market Data | yfinance |
| Local Storage | SQLite |
| Testing | pytest |

---

## Project Structure

```text
TradeSim/
├── .streamlit/
├── gui/
│   └── views/
├── tests/
├── assets/
│   └── screenshots/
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

- Python 3
- pip
- Internet connection for downloading market data

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR-USERNAME/TradeSim.git
cd TradeSim
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the environment:

**Windows:**

```powershell
.venv\Scripts\Activate.ps1
```

**Linux / macOS:**

```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Download Historical Market Data

```bash
python data.py
```

This retrieves the historical market data required by the application and stores it locally.

### 5. Run TradeSim

```bash
python main_gui.py
```

Open the local URL displayed in the terminal to access the application.

### Optional: Run the Streamlit Interface

```bash
python -m streamlit run app.py
```

---

## Running Tests

Install pytest if necessary:

```bash
python -m pip install pytest
```

Run the tests:

```bash
python -m pytest -q tests
```

The test suite covers areas including account handling, order execution, portfolio calculations, market-data validation, forecasting and prediction verification.

---

## Screenshots

Application screenshots will be added here to demonstrate the main features:

- Introduction
- Market exploration
- Virtual trading
- Portfolio management
- Stock prediction
- Monte Carlo risk analysis
- Forecast verification

---

## Data and Storage

TradeSim retrieves historical market data through the `yfinance` library.

Downloaded data and locally generated application information are stored on the user's machine rather than being included in the public repository.

Users should review the relevant data-provider terms before downloading or using market data.

---

## Limitations

- TradeSim is an educational simulation platform, not a brokerage service.
- It does not execute real stock-market transactions.
- The simulated order book is based on assumptions and is not an actual exchange Level-2 order book.
- Monte Carlo forecasts depend on historical statistical assumptions.
- The models cannot account for every market condition or sudden market-regime change.
- Forecast ranges do not guarantee future prices or returns.
- Historical forecast verification does not establish guaranteed future predictive accuracy.

**TradeSim is intended for educational exploration and experimentation only. It should not be used as the basis for real investment decisions.**

---

## Project Purpose

TradeSim was developed as an academic software project to create an interactive learning environment for exploring financial markets, virtual trading, portfolio management and simulation-based risk analysis.
