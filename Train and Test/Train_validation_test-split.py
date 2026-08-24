"""import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

#Features
X = np.array([[1],[2],[3],[4],[5]])
#target
y = np.array([40,45,50,60,65])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=63
)

#create model
model = LinearRegression()

scaler = StandardScaler()
#learn the mean and std. deviation from the training data, then scale the training data.
X_train_scaled = scaler.fit_transform(X_train)
#print the scaler.mean and scaler.scale
print("Mean:", scaler.mean_)
print("Std Deviaiton:", scaler.scale_)
print("Original:", X_train)
print("Scaled:", X_train_scaled)
#Use the mean and std. deviation already learned from the training data to scale the test data.S
X_test_scaled = scaler.transform(X_test)


#Train Model
model.fit(X_train_scaled,y_train)

#Make Prediction
prediction = model.predict(X_test_scaled)

print("Predcition:",prediction)
print("weight:",model.coef_)
print("bias:",model.intercept_)

print("X_train:")
print(X_train)

print("y_train:")
print(y_train)

print("X_test:")
print(X_test)

print("y_test:")
print(y_test)
"""


import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
#Feature
#[Size,bedrooms,age]
X = np.array([[500,1,20],
              [800,2,15],
              [1000,2,10],
              [1500,3,5],
              [2000,4,2]
            ])

#target price in lakhs
y = np.array([30,45,55,80,110])

X_train, X_test, y_train, y_test = train_test_split(
    X,y, test_size = 0.2, random_state=42
)

#model
model = LinearRegression()
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
print("Mean:", scaler.mean_)
print("Std Deviaiton:", scaler.scale_)
print("Original:", X_train)
print("Scaled:", X_train_scaled)
X_test_scaled = scaler.transform(X_test)
model.fit(X_train_scaled,y_train)

print("weight:",model.coef_)
print("bias:",model.intercept_)


#Make Prediction
prediction = model.predict(X_test_scaled)

print("Predicted price:",prediction)
print("Predcition:",prediction)
print("weight:",model.coef_)
print("bias:",model.intercept_)

print("X_train:")
print(X_train)

print("y_train:")
print(y_train)

print("X_test:")
print(X_test)

print("y_test:")
print(y_test)