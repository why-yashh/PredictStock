import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix 
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from imblearn.ensemble import BalancedRandomForestClassifier
from imblearn.over_sampling import SMOTE
from sklearn.metrics import accuracy_score

excel_file = r"C:\Users\Nikhil Rai\Documents\nikhindawialgotrad\stockdata\500087_CIPLA\500087_CIPLA_1d.csv"
df = pd.read_csv(excel_file)

plt.figure(figsize=(12, 6))
plt.plot(df['Date'], df['Close'], label='Close Price')
plt.xlabel('Date')
plt.ylabel('Price')
plt.title('Original Stock Data')
plt.legend()
plt.xticks(rotation = 90)
plt.show()

window_size = 10 
df['MA'] = df['Close']-df['Close'].rolling(window=window_size).mean()

plt.figure(figsize=(12, 6))
plt.plot(df['Date'], df['Close'], label='Close Price')
plt.plot(df['Date'], df['MA'], label='MA', linestyle='--')
plt.xlabel('Date')
plt.ylabel('Price')
plt.title('Stock Data with Moving Average (MA)')
plt.legend()
plt.xticks(rotation = 90)
plt.show()

from ta.momentum import RSIIndicator
rsi_window = 10
indicator_rsi = RSIIndicator(close=df['Close'], window=rsi_window)
df['RSI'] = indicator_rsi.rsi()

print(df)

plt.figure(figsize=(12, 6))
plt.plot(df['Date'], df['RSI'], label='RSI', color='orange')
plt.axhline(y=70, color='r', linestyle='--', label='Overbought (70)')
plt.axhline(y=30, color='g', linestyle='--', label='Oversold (30)')
plt.xlabel('Date')
plt.ylabel('RSI')
plt.title('Relative Strength Index (RSI)')
plt.legend()
plt.xticks(rotation = 90)
plt.show()

from ta.momentum import ROCIndicator
roc_window = 10
indicator_roc = ROCIndicator(close=df['Close'], window=roc_window)
df['ROC'] = indicator_roc.roc()

plt.figure(figsize=(12, 6))
plt.plot(df['Date'], df['ROC'], label='ROC', color='purple')
plt.axhline(y=0, color='r', linestyle='--', label='Zero Line')
plt.xlabel('Date')
plt.ylabel('ROC')
plt.title('Rate of Change (ROC)')
plt.legend()
plt.xticks(rotation = 90)
plt.show()

columns_to_normalize = ['MA', 'RSI', 'ROC']

scaler = StandardScaler()

df[columns_to_normalize] = scaler.fit_transform(df[columns_to_normalize])

window_size = 10

for i in range(len(df)):
    if i<window_size:
        df['Box'] = 0
    elif i>=window_size:
        temp_df = df[i-window_size:i-1]
        prices_list = temp_df['Close'].to_list() + temp_df['Close'].to_list()
        
        if df['Close'].iloc[i]> max(prices_list):
            df['Box'].iloc[i] = 1
        elif df['Close'].iloc[i]< max(prices_list) and df['Close'].iloc[i]>min(prices_list):
            df['Box'].iloc[i] = 0
        elif df['Close'].iloc[i]<min(prices_list):
            df['Box'].iloc[i] = -1
        else:
            df['Box'].iloc[i] = 0

print(df)

csv_file_path = r'C:\Users\Nikhil Rai\Documents\nikhindawialgotrad\output.csv'

df.to_csv(csv_file_path, index=False)

xdata = {'MA':[], 'ROC':[],'RSI':[],'Box':[]}
ydata = {'State':[]}
x1 = []
x2 = []
x3 = []
x4 = []
y = []

for i in range(window_size,len(df)-5):
        # xdata['MA'].append(df['MA'].iloc[i])
        # xdata['ROC'].append(df['ROC'].iloc[i])
        # xdata['RSI'].append(df['RSI'].iloc[i])
        # xdata['Box'].append(df['Box'].iloc[i])

        # ydata['State'].append(df['Box'].iloc[i+5])
        x1.append(df['MA'].iloc[i])
        x2.append(df['ROC'].iloc[i])
        x3.append(df['RSI'].iloc[i])
        x4.append(df['Box'].iloc[i])
        y.append(df['Box'].iloc[i+5])

# res1 = xdata.items()
# x_data = list(res1)
xdata = np.vstack((x1,x2,x3,x4)).T
ydata = np.array(y).T
print('-----------------')
print(xdata.size)
print(ydata.size)
print('------------------')

csv_file_path = 'xdata.csv'

np.savetxt(r'C:\Users\Nikhil Rai\Documents\nikhindawialgotrad\xdata.csv', xdata, delimiter=',')

csv_file_path = 'ydata.csv'

np.savetxt(r'C:\Users\Nikhil Rai\Documents\nikhindawialgotrad\ydata.csv', ydata, delimiter=',')

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(xdata, ydata, test_size=0.2, random_state=42)

# Apply SMOTE to handle class imbalance
smote = SMOTE(random_state=42)
X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)

# Instantiate the RandomForestClassifier
classifier = RandomForestClassifier(n_estimators=100, random_state=42)

# Train the classifier
classifier.fit(X_train_resampled, y_train_resampled)

# Make predictions on the test data
y_pred = classifier.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

# Print accuracy
print(f"Accuracy: {accuracy * 100:.2f}%")

# Compute the confusion matrix
conf_matrix = confusion_matrix(y_test, y_pred)

# Print the confusion matrix
print("Confusion Matrix:")
print(conf_matrix)