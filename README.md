# Time Series Forecasting with RNNs – From Classical Models to Deep Learning

This project documents my step-by-step learning and implementation of time series forecasting using both statistical and deep learning approaches. The goal was to understand how sequential data can be modeled, starting from traditional techniques like ARIMA and progressing toward advanced neural network architectures such as RNN, LSTM, GRU, and WaveNet.

All experiments were performed using daily public transportation ridership data.

---

## Project File

* rnn_forcasting.py – End-to-end implementation of time series forecasting using ARIMA and multiple deep learning models

---

# Objective

The goals of this work were:

* Understand time series structure and seasonality
* Perform preprocessing and visualization of sequential data
* Apply classical forecasting methods (ARIMA)
* Build custom datasets for sequential learning
* Implement RNNs from scratch and using PyTorch
* Extend models to multi-step forecasting
* Explore advanced architectures like LSTM, GRU, and WaveNet
* Compare univariate and multivariate forecasting approaches

---

# Dataset Preparation

The dataset contains daily ridership information with the following features:

* date
* day_type
* bus
* rail

Steps performed:

1. Loaded dataset using pandas with date parsing
2. Renamed columns for clarity
3. Sorted data chronologically
4. Set date as index for time-based operations
5. Removed duplicate rows
6. Dropped unnecessary column (`total`)
7. Converted numeric columns from string format (removed commas)

---

# Data Visualization and Seasonality Analysis

* Plotted a subset of data (3 months)
* Observed repeating weekly patterns in ridership
* Identified strong seasonality in both bus and rail data

Weekly differencing:

* Computed difference with a lag of 7 days
* Compared original data vs differenced data

Observations:

* Weekly patterns became more stable after differencing
* Helped in understanding repeating cycles

---

# Error Analysis

* Computed absolute differences between weekly values

* Calculated relative error using:

  Absolute Error / Actual Value

* Estimated how strong weekly patterns are

Learning:

* Raw error alone is not enough; relative error gives better interpretation

---

# Monthly Aggregation and Trend Analysis

* Resampled daily data into monthly averages
* Computed 12-month rolling averages

Observations:

* Long-term trends became visible
* Seasonal noise reduced significantly

---

# ARIMA (SARIMA) Model

Used:

* ARIMA with seasonal components

Parameters:

* order = (1, 0, 0)
* seasonal_order = (0, 1, 1, 7)

Approach:

* Modeled rail time series
* Performed one-step forecasting
* Extended to rolling forecasts across multiple days

Evaluation:

* Used Mean Absolute Error (MAE)
* Compared predicted vs actual values

Learning:

* Seasonal ARIMA captures weekly patterns effectively
* Rolling predictions improve evaluation realism

---

# Custom Time Series Dataset

Created a PyTorch Dataset class:

* Generates sliding windows of fixed length
* Each window is used as input
* Next value is used as target

Example:

Window: [t1, t2, t3] → Target: t4

Learning:

* Windowing is essential for training sequence models
* Converts time series into supervised learning format

---

# DataLoader and Batching

* Used PyTorch DataLoader for batching
* Enabled shuffling for training
* Separated data into:

  * Training set
  * Validation set
  * Test set

Learning:

* Efficient batching improves training performance
* Data splitting prevents overfitting

---

# Baseline Model (Linear Model)

Model:

* Flatten layer + Linear layer

Purpose:

* Establish baseline performance before RNN

Learning:

* Simple models can already capture some patterns
* Useful for comparison with complex models

---

# Custom RNN Implementation (From Scratch)

Built a simple RNN manually:

* Combined input and hidden state
* Used a linear layer followed by tanh activation
* Iterated through each timestep

Process:

* For each timestep:

  * Combine current input and previous hidden state
  * Update hidden state
* Final hidden state used for prediction

Learning:

* RNNs maintain memory through hidden states
* Sequential processing is key to time series modeling

---

# RNN Using PyTorch Built-in Layer

Used:

* nn.RNN

Features:

* Handles hidden state internally
* Uses tanh activation by default
* Supports batch-first input

Learning:

* Built-in layers simplify implementation
* Efficient and optimized compared to manual loops

---

# Deep RNN (Multiple Layers)

Extended RNN:

* Added multiple layers using num_layers parameter

Observations:

* Improved performance over single-layer RNN

Learning:

* Deeper networks capture more complex patterns
* Stacking layers increases model capacity

---

# Multivariate Time Series Forecasting

Extended dataset:

* Included both rail and bus
* Added next day’s day_type as a feature
* Applied one-hot encoding

Learning:

* Additional features improve prediction accuracy
* Contextual information (like day type) is valuable

---

# Multi-step Forecasting (Recursive)

Approach:

* Predict next value
* Feed prediction back as input
* Repeat for multiple steps

Example:

* Predict 14 days ahead

Issue:

* Errors accumulate over time

Learning:

* Recursive forecasting is simple but unstable for long horizons

---

# Direct Multi-step Forecasting

Created dataset:

* Input: past window
* Output: next 14 days

Model:

* Output layer predicts multiple values at once

Learning:

* Avoids error accumulation
* More stable for long-term forecasting

---

# Sequence-to-Sequence Learning

Created Seq2Seq dataset:

* Input: sequence of past values
* Output: sequence of future values

Learning:

* Enables full sequence prediction
* Useful for complex temporal dependencies

---

# LSTM Model

Used:

* nn.LSTM

Features:

* Handles long-term dependencies
* Uses gates (input, forget, output)

Learning:

* LSTM overcomes vanishing gradient problem
* Better for long sequences than simple RNN

---

# Manual LSTM with LSTMCell

Implemented:

* Step-by-step LSTM using LSTMCell
* Maintained:

  * Hidden state (short-term memory)
  * Cell state (long-term memory)

Learning:

* Provides deeper understanding of LSTM internals
* Allows customization (dropout, normalization)

---

# GRU Model

Used:

* nn.GRU

Features:

* Simpler than LSTM
* Combines memory mechanisms

Learning:

* GRU performs similarly with fewer parameters
* Faster training compared to LSTM

---

# Downsampling with CNN + RNN

Model:

* Conv1D layer for downsampling
* Followed by GRU

Purpose:

* Reduce sequence length
* Extract local patterns before RNN

Learning:

* CNN + RNN combination improves efficiency
* Useful for long sequences

---

# WaveNet-inspired Model

Implemented:

* Causal convolution (no future leakage)
* Dilated convolutions

Features:

* Increasing receptive field
* Captures long-range dependencies

Learning:

* Dilated convolutions are powerful for time series
* Avoid sequential bottlenecks of RNNs

---

# Training Strategy

* Loss function: Huber Loss
* Optimizer: SGD with momentum
* Metric: Mean Absolute Error (MAE)
* Learning rate scheduling using ReduceLROnPlateau

Learning:

* Proper training strategy is critical
* Learning rate scheduling improves convergence

---

# Key Learnings

* Time series data requires careful preprocessing and ordering
* Seasonality plays a major role in forecasting
* ARIMA is effective for structured patterns
* RNNs capture sequential dependencies through hidden states
* LSTM and GRU handle long-term dependencies better
* Multivariate data significantly improves predictions
* Recursive forecasting accumulates errors
* Direct multi-step forecasting is more stable
* CNN + RNN and WaveNet provide advanced modeling capabilities

---

# Conclusion

This project demonstrates a complete progression from basic time series analysis to advanced deep learning architectures. By implementing models from scratch and using built-in PyTorch modules, it builds both conceptual understanding and practical skills required for real-world forecasting problems.
