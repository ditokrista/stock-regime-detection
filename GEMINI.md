# Stock Regime Detection

## Project Overview
This project is a Python-based software application aimed at stock regime detection. The primary functionality implemented so far is a simple stock data loader (`StockDataLoader` in `data_loader.py`), which uses the Financial Modeling Prep (FMP) API to fetch historical OHLCV (Open, High, Low, Close, Volume) data. The fetched data is cached in memory locally to minimize API calls and formatted into a Pandas DataFrame.

**Key Technologies:**
- **Python**
- **Pandas** (for data manipulation and structuring)
- **NumPy**
- **Requests** (for API communication)

## Building and Running
As of now, the project consists of standalone Python scripts rather than a packaged application.

### Prerequisites
You need to install the dependencies required by the data loader:
```bash
pip install pandas numpy requests
```

### Running the Data Loader
You can run the `data_loader.py` script directly to fetch recent stock data. The script will prompt for your FMP API key if it's not set in the environment.

```bash
# To run directly:
python data_loader.py
```

Alternatively, you can set the API key in your environment before running:
```bash
export FMP_API_KEY="your_api_key_here"
python data_loader.py
```

## Development Conventions
Based on the existing codebase, the following conventions are observed:
- **Type Hinting:** Extensive use of Python type hints (`typing` module) to specify parameter and return types.
- **Documentation:** Classes and methods are well-documented using docstrings explaining functionality, arguments, and return types.
- **Error Handling:** Graceful API error handling by raising specific standard exceptions (`ValueError`, `TimeoutError`, `ConnectionError`) and tracking standard API limits/errors.
- **Caching:** An in-memory cache is used for storing API responses to avoid redundant data fetching.
