import pandas as pd 
import numpy as  np
import matplotlib.pyplot as plt
import yfinance as yf
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

data=yf.download("GOOGL", start="2022-01-01", end="2025-01-01")
print(data.head())

x= data[['Open', 'High', 'Low', 'Volume']]
y=data['Close']

x_train, x_test, y_train, y_test=train_test_split(x,y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(x_train, y_train)

prediction = model.predict(x_test)
print(prediction[:1000])

score = model.score(x_test, y_test)
print("Accuracy:",score)


plt.figure(figsize=(10,5))
plt.plot(y_test.values, label="Actual Price")
plt.plot(prediction, label="Predicted price")
plt.xlabel("Days")
plt.ylabel("Price")
plt.title("Stock Price Prediction")
plt.legend()
plt.show()