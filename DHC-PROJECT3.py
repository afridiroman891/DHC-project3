#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


df = pd.read_csv("D:\\house_prices_dataset.csv")
print("Dataset successfully loaded. Shape:", df.shape)


df_encoded = pd.get_dummies(df, columns=['Location'], drop_first=True)


X = df_encoded.drop(columns=['Price'])
y = df_encoded['Price']


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print("Data split completed. Training samples:", X_train.shape[0], "| Test samples:", X_test.shape[0])


lr_model = LinearRegression()
lr_model.fit(X_train, y_train)
lr_pred = lr_model.predict(X_test)


gb_model = GradientBoostingRegressor(random_state=42)
gb_model.fit(X_train, y_train)
gb_pred = gb_model.predict(X_test)


lr_mae = mean_absolute_error(y_test, lr_pred)
lr_rmse = np.sqrt(mean_squared_error(y_test, lr_pred))


gb_mae = mean_absolute_error(y_test, gb_pred)
gb_rmse = np.sqrt(mean_squared_error(y_test, gb_pred))

print("\n================ EVALUATION METRICS ================")
print(f"Linear Regression:")
print(f"  - Mean Absolute Error (MAE) : ${lr_mae:,.2f}")
print(f"  - Root Mean Squared Error (RMSE): ${lr_rmse:,.2f}")
print(f"\nGradient Boosting Regressor:")
print(f"  - Mean Absolute Error (MAE) : ${gb_mae:,.2f}")
print(f"  - Root Mean Squared Error (RMSE): ${gb_rmse:,.2f}")
print("====================================================\n")


fig, axes = plt.subplots(1, 2, figsize=(15, 6))


axes[0].scatter(y_test, lr_pred, color='royalblue', alpha=0.7, edgecolors='k')
axes[0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2, label='Perfect Prediction')
axes[0].set_title('Linear Regression: Actual vs Predicted Prices')
axes[0].set_xlabel('Actual Price ($)')
axes[0].set_ylabel('Predicted Price ($)')
axes[0].grid(True, linestyle='--', alpha=0.5)
axes[0].legend()


axes[1].scatter(y_test, gb_pred, color='seagreen', alpha=0.7, edgecolors='k')
axes[1].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2, label='Perfect Prediction')
axes[1].set_title('Gradient Boosting: Actual vs Predicted Prices')
axes[1].set_xlabel('Actual Price ($)')
axes[1].set_ylabel('Predicted Price ($)')
axes[1].grid(True, linestyle='--', alpha=0.5)
axes[1].legend()

plt.tight_layout()

plt.savefig('actual_vs_predicted.png', dpi=300)
plt.show()

print("Visualization saved as 'actual_vs_predicted.png'.")


results_df = pd.DataFrame({
    'Actual_Price': y_test,
    'Linear_Regression_Predicted': np.round(lr_pred, 2),
    'Gradient_Boosting_Predicted': np.round(gb_pred, 2)
}).reset_index(drop=True)

results_df.to_csv('house_price_predictions.csv', index=False)
print("Detailed predictions exported to 'house_price_predictions.csv'.")


# In[ ]:




