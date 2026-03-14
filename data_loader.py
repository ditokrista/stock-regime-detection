import numpy as np
import pandas as pd
import requests
import os
import sys
from typing import Any, Optional
from datetime import datetime, timedelta


class StockDataLoader:
    """
    Simple stock data loader using Financial Modeling Prep (FMP) API.
    
    Features:
    - Fetches historical OHLCV data
    - Caches data locally to minimize API calls
    - Handles errors gracefully
    """
    
    BASE_URL = "https://financialmodelingprep.com/stable/"
    
    def __init__(self, api_key: str):
        """
        Initialize the data loader with your FMP API key.
        
        Get a free API key at: https://financialmodelingprep.com/developer/docs/
        """
        self.api_key = api_key
        self._cache = {}  # Simple in-memory cache
        self.last_error = None  # Store last error info
        self.last_status_code = None  # Store last HTTP status code
    
    def get_historical_data(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        period: str = "daily"
    ) -> pd.DataFrame:
        """
        Fetch historical stock price data.
        
        Args:
            symbol: Stock ticker symbol (e.g., 'AAPL', 'MSFT')
            start_date: Start date in 'YYYY-MM-DD' format (optional)
            end_date: End date in 'YYYY-MM-DD' format (optional)
            period: 'daily' or 'hourly' (default: 'daily')
        
        Returns:
            DataFrame with columns: date, open, high, low, close, volume
        """
        if period != "daily":
            self.last_error = "Only daily period is supported."
            raise ValueError(self.last_error)

        # Check cache first
        cache_key = f"{symbol}_{start_date}_{end_date}_{period}"
        if cache_key in self._cache:
            return self._cache[cache_key].copy()
        
        # Build API endpoint
        endpoint = "historical-price-eod/full"
        params = {"symbol": symbol, "apikey": self.api_key}
        
        if start_date:
            params["from"] = start_date
        if end_date:
            params["to"] = end_date
        
        # Fetch data
        data = self._fetch_data(endpoint, params)
        rows = self._extract_historical_rows(data)
        
        if not rows:
            self.last_error = f"No historical data found for {symbol}"
            raise ValueError(self.last_error)
        
        # Convert to DataFrame
        df = pd.DataFrame(rows)
        df = df.rename(columns={
            "date": "date",
            "open": "open",
            "high": "high", 
            "low": "low",
            "close": "close",
            "volume": "volume"
        })

        required_columns = ["date", "open", "high", "low", "close", "volume"]
        missing_columns = [column for column in required_columns if column not in df.columns]
        if missing_columns:
            self.last_error = f"Missing expected columns: {', '.join(missing_columns)}"
            raise ValueError(self.last_error)
        
        # Ensure proper data types
        df = df[required_columns].copy()
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        numeric_cols = ["open", "high", "low", "close", "volume"]
        for column in numeric_cols:
            df[column] = pd.to_numeric(df[column], errors="coerce")
        df = df.dropna(subset=["date", "open", "high", "low", "close"])
        if df.empty:
            self.last_error = f"No valid historical data found for {symbol}"
            raise ValueError(self.last_error)
        
        # Sort by date ascending
        df = df.sort_values("date").reset_index(drop=True)
        
        # Cache the result
        self._cache[cache_key] = df.copy()
        
        return df
    
    def get_recent_data(self, symbol: str, days: int = 365) -> pd.DataFrame:
        """
        Fetch recent stock data for the last N days.
        
        Args:
            symbol: Stock ticker symbol
            days: Number of days to fetch (default: 365)
        
        Returns:
            DataFrame with historical price data
        """
        end_date = datetime.now()
        start_date = end_date - timedelta(days=days)
        
        return self.get_historical_data(
            symbol,
            start_date=start_date.strftime("%Y-%m-%d"),
            end_date=end_date.strftime("%Y-%m-%d")
        )

    def _extract_historical_rows(self, data: Any) -> list:
        if isinstance(data, list):
            return data
        if isinstance(data, dict):
            for key in ("historical", "data", "results"):
                if isinstance(data.get(key), list):
                    return data[key]
        self.last_error = f"Unexpected response format: {type(data).__name__}"
        raise ValueError(self.last_error)
    
    def _fetch_data(self, endpoint: str, params: dict) -> Any:
        """
        Make API request and return JSON response.
        
        Handles common errors and provides helpful messages.
        """
        url = f"{self.BASE_URL.rstrip('/')}/{endpoint.lstrip('/')}"
        self.last_error = None
        self.last_status_code = None
        
        try:
            response = requests.get(url, params=params, timeout=30)
            self.last_status_code = response.status_code
            response.raise_for_status()
            
            data = response.json()
            
            # Check for API error messages
            if isinstance(data, dict):
                if "Error Message" in data:
                    self.last_error = data["Error Message"]
                    raise ValueError(f"API Error: {data['Error Message']}")
                if "error" in data and data["error"]:
                    self.last_error = str(data["error"])
                    raise ValueError(f"API Error: {self.last_error}")
                if "message" in data and not any(isinstance(data.get(key), list) for key in ("historical", "data", "results")):
                    self.last_error = str(data["message"])
                    raise ValueError(f"API Error: {self.last_error}")
            
            return data
            
        except requests.exceptions.Timeout:
            self.last_error = "Request timed out"
            raise TimeoutError("Request timed out. Please try again.")
        except requests.exceptions.HTTPError as e:
            if response.status_code == 401:
                self.last_error = "Invalid API key"
                raise ValueError("Invalid API key. Check your credentials.")
            self.last_error = str(e)
            raise ConnectionError(f"HTTP error: {e}")
        except requests.exceptions.RequestException as e:
            self.last_error = str(e)
            raise ConnectionError(f"Network error: {e}")


# Convenience function for quick data loading
def load_stock(symbol: str, api_key: str, days: int = 365) -> pd.DataFrame:
    """
    Quick function to load stock data.
    
    Example:
        df = load_stock("AAPL", "your_api_key", days=30)
        print(df.head())
    """
    loader = StockDataLoader(api_key)
    return loader.get_recent_data(symbol, days=days)


if __name__ == "__main__":
    # Get API key from environment or prompt
    api_key = os.environ.get("FMP_API_KEY")
    if not api_key:
        print("FMP API key not found in environment.")
        api_key = input("Enter your FMP API key: ").strip()
    
    # Example: Load Apple stock data for the last 30 days
    symbol = "AAPL"
    print(f"\nFetching {symbol} stock data...")
    
    loader = StockDataLoader(api_key)
    
    try:
        df = loader.get_recent_data(symbol, days=30)
        
        print(f"\nSuccessfully loaded {len(df)} days of data for {symbol}")
        print("\nFirst 5 rows:")
        print(df.head())
        print("\nLast 5 rows:")
        print(df.tail())
        print(f"\nData types:\n{df.dtypes}")
        
    except Exception as e:
        print(f"\nError: {e}")
        sys.exit(1)
    finally:
        print(f"\n--- API Call Summary ---")
        print(f"Status Code: {loader.last_status_code}")
        print(f"Error: {loader.last_error if loader.last_error else 'None'}")
