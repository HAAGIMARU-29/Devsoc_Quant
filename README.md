# SentimentAnalysisCrypto

This repository contains code and data for combining market-price time series and news/Twitter sentiment to explore cryptocurrency trading strategies using LSTM-based models.

**Project Overview**
- **Goal:** Build a pipeline that ingests price time-series and text-derived sentiment, trains LSTM models to predict short-term price movements or signals, and evaluate a simple trading algorithm.
- **Languages & libs:** Python, PyTorch (model training + saved weights), common data-science libs (pandas, numpy, scikit-learn, nltk/vader or similar for sentiment preprocessing).

**Data Sources (in this repo)**
- **Price series (historical):** [SentimentAnalysisCrypto/data/BTCUSDT_closing.csv](SentimentAnalysisCrypto/data/BTCUSDT_closing.csv) — daily/periodic BTC-USDT closing prices used for modeling and feature construction.
- **Aggregated news sentiment per day:** [SentimentAnalysisCrypto/data/news_sentiment_perday.csv](SentimentAnalysisCrypto/data/news_sentiment_perday.csv) — daily aggregated sentiment scores computed from scraped news sources / models.
- **LSTM price windows & additional series:** files under [SentimentAnalysisCrypto/lst_price](SentimentAnalysisCrypto/lst_price) including:
  - [SentimentAnalysisCrypto/lst_price/BTCUSDT_closing.csv](SentimentAnalysisCrypto/lst_price/BTCUSDT_closing.csv)
  - [SentimentAnalysisCrypto/lst_price/ETHUSDT_closing.csv](SentimentAnalysisCrypto/lst_price/ETHUSDT_closing.csv)
  - [SentimentAnalysisCrypto/lst_price/final_perday_bt.csv](SentimentAnalysisCrypto/lst_price/final_perday_bt.csv)
  - [SentimentAnalysisCrypto/lst_price/final_perday_eth.csv](SentimentAnalysisCrypto/lst_price/final_perday_eth.csv)
  - [SentimentAnalysisCrypto/lst_price/final_perday_bt_twitter.csv](SentimentAnalysisCrypto/lst_price/final_perday_bt_twitter.csv)

**Code layout (important files)**
- **Price & data collection:** [SentimentAnalysisCrypto/binanceData.py](SentimentAnalysisCrypto/binanceData.py) and [SentimentAnalysisCrypto/src/getting_data/binanceData.py](SentimentAnalysisCrypto/src/getting_data/binanceData.py) — scripts to fetch historical price data from Binance.
- **Sentiment model(s):** [SentimentAnalysisCrypto/news_model.pth](SentimentAnalysisCrypto/news_model.pth) and [SentimentAnalysisCrypto/src/News/news_model.pth](SentimentAnalysisCrypto/src/News/news_model.pth) — saved model weights for the news sentiment extractor.
- **Training & trading experiments:** [SentimentAnalysisCrypto/src/News/train.py](SentimentAnalysisCrypto/src/News/train.py), [SentimentAnalysisCrypto/src/News/trading_algo.py](SentimentAnalysisCrypto/src/News/trading_algo.py), [SentimentAnalysisCrypto/src/Twitter/Train.py](SentimentAnalysisCrypto/src/Twitter/Train.py), and [SentimentAnalysisCrypto/src/Twitter/trading_algo.py](SentimentAnalysisCrypto/src/Twitter/trading_algo.py).
- **Model definition:** [SentimentAnalysisCrypto/src/base_model/base_model.py](SentimentAnalysisCrypto/src/base_model/base_model.py) — contains the LSTM-based model definition used by experiments.

**Model / LSTM architecture (high-level)**
- **Purpose:** Use recurrent networks (LSTM) to learn temporal dependencies in sequential inputs (price windows and/or per-day sentiment series) and produce predictions (e.g., next-day return, direction, or a trading signal).
- **Input:** sliding windows of past price features (close, returns, normalized values) optionally concatenated with daily sentiment features (news and/or Twitter aggregated scores).
- **Core architecture:** a PyTorch LSTM encoder followed by one or more fully-connected layers. Typical components:
  - Input linear layer (optional) to project features to model embedding size.
  - Stacked LSTM layers (configurable `num_layers`), with `hidden_size` controlling the model capacity.
  - Dropout between LSTM layers for regularization.
  - Final fully-connected (`Linear`) head mapping the last hidden state (or pooled outputs) to prediction targets (regression or classification).
- **Loss & training:** regression losses (MSE) for continuous targets or cross-entropy / BCE for directional/class predictions. Training and hyperparameters are defined in the training scripts in `src/News/train.py` and `src/Twitter/Train.py`.
- **Where to inspect exact choices:** open `src/base_model/base_model.py` and the training scripts to see the exact `hidden_size`, `num_layers`, sequence length, and optimizer/scheduler settings.

**Usage / Quick start**
- Install dependencies from `SentimentAnalysisCrypto/requirements.txt`.
- Prepare price and sentiment CSVs in the `data/` or `lst_price/` folders (existing CSVs provide an example).
- Train or evaluate models using the training scripts:
  - Train news model: `python src/News/train.py`
  - Run trading backtest: `python src/News/trading_algo.py` or `python src/Twitter/trading_algo.py`

**Notes & next steps**
- The repository includes example notebooks in `SentimentAnalysisCrypto/lst_price` (e.g., `lstm.ipynb`, `trading_algo.ipynb`) for exploratory analysis and quick experiments.

