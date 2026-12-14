
# Bangalore Housing Price Prediction 🏡

This project predicts housing prices in Bangalore using various regression models. It involves cleaning and processing real-world housing data, engineering relevant features, handling outliers, and training machine learning models to make accurate price predictions.

Built during my data science internship at Knowledge Solutions India.

## 📁 Dataset

The dataset used is `Bengaluru_House_Data.csv`, which contains details such as:
- Area type
- Availability
- Location
- Size (e.g., 2 BHK)
- Society
- Total square feet
- Number of bathrooms and balconies
- Price

## 🔍 Project Highlights

- **Data Cleaning:** Missing value handling and irrelevant feature removal.
- **Feature Engineering:** Extracted numeric BHK and square footage, and derived useful metrics like price per square foot.
- **Outlier Removal:** Removed data points with unrealistic room sizes or prices.
- **Encoding:** Label and one-hot encoding for categorical data.
- **Modeling:** Trained an XGBoost regressor on an 80/20 train-test split.
- **Saving Artifacts:** Final model and categorical metadata saved using `pickle` and `json`.

## 🛠 Technologies Used

- Python 3.x
- Pandas, NumPy
- Scikit-learn
- XGBoost
- Matplotlib, Seaborn
- Pickle, JSON

## 🚀 How to Run

1. Clone the repository or download the `.py` script.
2. Ensure `Bengaluru_House_Data.csv` is present in the same directory.
3. Install required libraries:
   ```
   pip install pandas numpy matplotlib seaborn scikit-learn xgboost
   ```
4. Run the script:
   ```
   python bangalore_housing_price_prediction.py
   ```
5. The trained model will be saved as:
   - `bangalore_price_model.pkl`
   - `columns.json`

## 📊 Results

XGBoost regressor, 80/20 split (`random_state=42`), 8,498 listings after cleaning and outlier removal (6,798 train / 1,700 test):

| Metric | Test set |
|---|---|
| R² | 0.836 |
| MAE | 21.5 lakhs |

## 📈 Output

- Trained model accuracy (R² score)
- Cleaned and preprocessed dataset ready for deployment or API integration

## ✍️ Author

L S Ganesh Rathnam
