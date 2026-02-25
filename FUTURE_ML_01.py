# E-COMMERCE SALES & PROFIT FUTURE PREDICTION

# ---------- 1. IMPORT LIBRARIES ----------
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score

# ---------- 2. LOAD DATA ----------
df = pd.read_csv("ecommerce_sales_data.csv")

print("Dataset Shape:", df.shape)

# ---------- 3. CLEAN DATA ----------
df.drop_duplicates(inplace=True)
df.dropna(inplace=True)

# ---------- 4. FEATURE ENGINEERING ----------
df['Order Date'] = pd.to_datetime(df['Order Date'])

df['Year'] = df['Order Date'].dt.year
df['Month'] = df['Order Date'].dt.month
df['Day'] = df['Order Date'].dt.day
df['DayOfWeek'] = df['Order Date'].dt.dayofweek
df['Quarter'] = df['Order Date'].dt.quarter

# ---------- 5. ENCODE CATEGORICAL COLUMNS ----------
le_product = LabelEncoder()
le_category = LabelEncoder()
le_region = LabelEncoder()

df['Product Name'] = le_product.fit_transform(df['Product Name'])
df['Category'] = le_category.fit_transform(df['Category'])
df['Region'] = le_region.fit_transform(df['Region'])

# ---------- 6. DEFINE FEATURES ----------
features = ['Product Name', 'Category', 'Region',
            'Quantity', 'Year', 'Month',
            'Day', 'DayOfWeek', 'Quarter']

X = df[features]
y_sales = df['Sales']
y_profit = df['Profit']

# ---------- 7. TRAIN TEST SPLIT ----------
X_train_s, X_test_s, y_train_s, y_test_s = train_test_split(
    X, y_sales, test_size=0.2, random_state=42)

X_train_p, X_test_p, y_train_p, y_test_p = train_test_split(
    X, y_profit, test_size=0.2, random_state=42)

# ---------- 8. TRAIN MODELS ----------
sales_model = RandomForestRegressor(n_estimators=200, random_state=42)
profit_model = RandomForestRegressor(n_estimators=200, random_state=42)

sales_model.fit(X_train_s, y_train_s)
profit_model.fit(X_train_p, y_train_p)

# ---------- 9. MODEL PERFORMANCE ----------
print("\n----- MODEL PERFORMANCE -----")
print("Sales R2:", r2_score(y_test_s, sales_model.predict(X_test_s)))
print("Profit R2:", r2_score(y_test_p, profit_model.predict(X_test_p)))

# 🔥 FUTURE DATE PROFIT PREDICTION FUNCTION

def predict_profit_for_date(future_date):

    future_date = pd.to_datetime(future_date)

    year = future_date.year
    month = future_date.month
    day = future_date.day
    dayofweek = future_date.dayofweek
    quarter = future_date.quarter

    total_profit = 0
    total_sales = 0
    region_wise_profit = {}

    # Average quantity for each product-category-region
    grouped = df.groupby(
        ['Product Name', 'Category', 'Region']
    )['Quantity'].mean().reset_index()

    for _, row in grouped.iterrows():

        product = row['Product Name']
        category = row['Category']
        region = row['Region']
        quantity = row['Quantity']

        input_data = np.array([[product,
                                category,
                                region,
                                quantity,
                                year,
                                month,
                                day,
                                dayofweek,
                                quarter]])

        predicted_profit = profit_model.predict(input_data)[0]
        predicted_sales = sales_model.predict(input_data)[0]

        total_profit += predicted_profit
        total_sales += predicted_sales

        region_name = le_region.inverse_transform([int(region)])[0]

        if region_name not in region_wise_profit:
            region_wise_profit[region_name] = 0

        region_wise_profit[region_name] += predicted_profit

    print("\n===================================")
    print("📅 Prediction for:", future_date.date())
    print("💰 Total Predicted Sales:", round(total_sales, 2))
    print("💰 Total Predicted Profit:", round(total_profit, 2))

    print("\n📊 Region-wise Profit:")
    for region, profit in region_wise_profit.items():
        print(region, ":", round(profit, 2))

    # ---------- BAR CHART ----------
    plt.figure(figsize=(10,6))

    regions = list(region_wise_profit.keys())
    profits = list(region_wise_profit.values())

    bars = plt.bar(regions, profits)

    plt.title(f"Predicted Profit Distribution on {future_date.date()}", fontsize=14)
    plt.xlabel("Region")
    plt.ylabel("Predicted Profit")

    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2,
                 yval,
                 round(yval,2),
                 ha='center',
                 va='bottom')

    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

    # ---------- PIE CHART ----------
    plt.figure(figsize=(7,7))
    plt.pie(profits,
            labels=regions,
            autopct='%1.1f%%',
            startangle=140)

    plt.title(f"Region-wise Profit Share on {future_date.date()}")
    plt.show()

# 🎯 USER INPUT

user_date = input("\nEnter future date (YYYY-MM-DD): ")
predict_profit_for_date(user_date)