# House Price Prediction

A machine learning course project that predicts house sale prices from features such as living area, neighborhood, year built and garage size. It compares linear regression, k-nearest neighbors (KNN) and a support vector machine (SVM).

## Files

| File | Contents |
|---|---|
| `House Price Prediction.ipynb` | Data cleaning, training and evaluation |
| `Report.pdf` | Project report |
| `DataSet.csv` | A different housing dataset (see [Data](#data)) |

## Data

The notebook uses an Ames, Iowa housing dataset with 10,200 rows and 20 columns, from [this Kaggle page](https://www.kaggle.com/code/emrearslan123/house-price-prediction/input). The target is `SalePrice`.

**The `DataSet.csv` in this repository is not that file.** It has 10,000 rows and different columns (`squareMeters`, `hasPool`, `price` and so on), so the notebook won't run on it.

## Method

1. Drop `Alley` (mostly empty) and `Id`.
2. Fill missing numbers with the median and missing categories with the most common value.
3. One-hot encode the categorical columns.
4. Scale the features.
5. Split 70% for training and 30% for testing.
6. Train each model and compare R² and mean absolute error (MAE).

## Results

| Model | Test R² | Test MAE | Valid? |
|---|---|---|---|
| SVM (polynomial kernel) | 87.48% | $19,430 | Yes, see note |
| KNN (k = 1) | 99.40% | $383 | No, target leakage |
| Linear regression | 100.00% | $0 | No, target leakage |

The linear regression and KNN inputs accidentally include `SalePrice` itself, so those two models were given the answer. Their scores don't show real predictive ability, and the report's conclusion that KNN is the best model shouldn't be relied on.

The SVM uses seven numeric features and does not include the price. Its score may still be optimistic if the dataset contains repeated houses, which hasn't been checked.

## Running it

1. Install the libraries: `pip install pandas numpy matplotlib seaborn scikit-learn graphviz`
2. Download the Ames dataset from the Kaggle page above.
3. Open the notebook in Google Colab and change the path in `pd.read_csv(...)` to your copy.
