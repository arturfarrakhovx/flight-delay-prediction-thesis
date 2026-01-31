# Flight Delay Prediction using Model Stacking


## Overview
This repository contains the implementation and source code for my Bachelor's thesis completed at the **Czech Technical University in Prague (CTU)**.

The thesis focuses on predicting flight delays using advanced machine learning methods, specifically the **Model Stacking** technique. The goal was to analyze the impact of historical and meteorological factors on prediction accuracy and design an ensemble approach that combines outputs from various models to improve robustness.

A dataset covering the year 2015 was created by combining flight records from the **Bureau of Transportation Statistics** with meteorological data. The final ensemble model achieved an RMSE of **7.97 minutes**, outperforming all individual base models.

## Approach

### 1. Data Preprocessing
The initial dataset (`flights2015.csv`) contained raw flight data that required significant cleaning to prevent data leakage and ensure data quality:
- **Data Cleaning:** Removed cancelled and diverted flights. Dropped redundant columns and features causing data leakage (e.g., `ARR_TIME`, `ACTUAL_ELAPSED_TIME`, `AIR_TIME`, as these are known only after landing).
- **Feature Engineering:**
  - Derived `WEEK_DAY` from flight dates.
  - Handled time formats: Converted `int64`/`float` time representations (e.g., `2400`) into standard `datetime` objects.
  - **K-Fold Target Encoding:** Applied to high-cardinality categorical features (`OP_CARRIER_FL_NUM`, `ORIGIN`, `DEST`, `Weather_Type`) to capture the relationship between categories and delay target without leakage.  

### 2. Exploratory Data Analysis (EDA)
An extensive analysis was performed to understand the distribution of delays and identify key patterns:
- **Outlier Handling:** Identified extreme delays (up to 33 hours). Applied IQR-based filtering and an empirical cap of 300 minutes to remove anomalies while preserving meaningful delay data.
- **Temporal Analysis:**
  - **Monthly:** Identified a significant drop in average delays during autumn months. Investigation showed this was due to a high volume of flights arriving earlier than scheduled (negative delays), not a data error.
  - **Weekly:** Saturday showed the lowest average delays, while Monday and Thursday had the highest.
  - **Hourly:** Delays peak around 19:00 and are lowest (often negative) in the early morning (05:00).
- **Correlation:** Found a strong positive correlation between Departure Delay (`DEP_DELAY`) and Arrival Delay (`ARR_DELAY`).

### 3. Weather Data Integration
To analyze the impact of meteorological conditions, weather data was integrated from the **NOAA National Centers for Environmental Information (NCEI)**.
- **Data Acquisition:**
  - Mapped IATA airport codes to specific weather station IDs (WBAN) using a manually compiled dictionary.
  - Downloaded hourly Local Climatological Data (LCD) for 2015 via the Web Accessible Folder (WAF).
  - Handled missing data by manually identifying alternative stations for airports with failed downloads and removing remote island airports (PPG, BQN) due to insufficient records.
- **Feature Extraction & Cleaning:**
  - Selected key meteorological parameters: *Temperature, Precipitation, Relative Humidity, Pressure, Visibility, Wind Speed, Sky Conditions, and Weather Type*.
  - **Parsing:** Processed METAR-like string formats using regex to extract meaningful categories for **Sky Conditions** (e.g., `CLR`, `OVC`) and **Weather Types** (e.g., `SN` for Snow, `FG` for Fog).
  - **Time Synchronization:** Adjusted weather timestamps for Daylight Savings Time to ensure alignment with flight schedules.
- **Merging Strategy:**
  - Joined flight data with weather data based on the **Destination Airport (`DEST`)** and **Estimated Arrival Time**, as landing conditions are critical for arrival delays.  
  - Implemented a backward **as-of merge** strategy to match each flight with the most recent weather report available prior to landing.  
- **Analysis:**  
  - Visualized the relationship between weather severity and delays, confirming that **lower visibility**, **higher wind speeds**, and **cloudier skies** (Overcast/Obscured) lead to higher average delays.
  - Identified specific severe weather phenomena (e.g., Freezing Fog, Heavy Snow) as significant contributors to extreme delays.

### 4. Modeling & Stacking
The core methodology of this thesis is a **two-level Model Stacking architecture**. This ensemble technique was chosen to leverage the strengths of different algorithms and improve generalization.

- **Level 1 (Base Models):**
  - **Random Forest:** A bagging ensemble of decision trees.
  - **Linear Regression:** Tested multiple variants including **Lasso (L1)**, **Ridge (L2)**, and a version with **discretized features** (binning continuous variables like Visibility and Wind Speed).
  - **XGBoost:** Gradient boosting framework.
  - **Multilayer Perceptron (MLP):** A custom Feedforward Neural Network implemented in **PyTorch** with early stopping.
- **Level 2 (Meta-Model):**
  - **Linear Regression:** Selected as the final meta-learner. It was trained on **Out-of-Fold (OOF)** predictions from the base models to avoid overfitting and ensure robust evaluation.
  - **Feature Importance:** Analysis revealed that predictions from MLP and XGBoost were the strongest contributors to the final decision.

## Results
- **Model Performance (RMSE on Holdout Set):**
  - Random Forest: 8.94 min
  - Linear Regression: 9.59 min
  - XGBoost: 8.36 min
  - MLP (Neural Network): 8.17 min
  - **Stacking Ensemble: 7.97 min**
- **Weather Impact:** Including weather data resulted in a **3.41% improvement** in RMSE compared to a model trained solely on flight data.
- **Key Findings:** While the meta-model generally captures the overall trend well, it **systematically underestimates delays** around the 50-minute mark (visible as a deviation below the ideal diagonal). It is also noticeable that it sometimes underestimates large delays.

![Predicted vs Actual Delays](actual_vs_predict.png)  
*(Scatter plot comparing actual vs. predicted delays on the holdout set)*

## Repository Structure
- `thesis.pdf` – Full text of the bachelor thesis.
- `code/` – Directory containing Jupyter notebooks and implementation.
  - `1. Data Preprocessing.ipynb` – Initial data cleaning and feature formatting.
  - `2. Data Analysis.ipynb` – Statistical analysis and visualization.
  - `3. Weather.ipynb` – Scraping, processing, and analysis of weather data.
  - `4. Models.ipynb` – Implementation of Base Models, Stacking ensemble, and Final Evaluation.
  - `data/` – Folder for input datasets and saved models.

## Technology Stack
- **Programming Language:** Python
- **Environment:** Jupyter Notebook
- **Data Processing:** `pandas`, `numpy`
- **Visualization:** `matplotlib`, `seaborn`
- **Weather Data Handling:** `requests`, `re`
- **Machine Learning:**
  - **Scikit-learn:** Random Forest, Linear Regression Models, KFold cross-validator.
  - **XGBoost:** Gradient Boosting Model.
  - **PyTorch:** Custom Feedforward Neural Network.
  - **Techniques:** Model Stacking, K-Fold Target Encoding, Out-of-Fold Predictions.

## Usage
To reproduce the results:
1. Install dependencies: `pip install -r code/requirements.txt`
2. Download the 2015 Flight Delays dataset from [Kaggle](https://www.kaggle.com/datasets/sherrytp/airline-delay-analysis).
3. Unzip the file, rename it to `flights2015.csv` and place it in `code/data/`.
4. Run the notebooks in the numbered order.

## Notes
- The thesis text is written in **Czech**, but this repository is documented in **English**.
- **Data License:** The Airline Delay dataset is licensed under the Open Data Commons Database Contents License (DbCL) v1.0.