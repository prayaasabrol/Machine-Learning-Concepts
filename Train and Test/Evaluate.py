import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
#Features
X = np.array([[1],[2],[3],[4],[5]])
#target
y = np.array([40,45,50,60,65])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=63
)

#create model
model = LinearRegression()

#Train Model
model.fit(X_train,y_train)

#Make Prediction
prediction = model.predict(X_test)

print("Predcition:",prediction)
print("weight:",model.coef_)
print("bias:",model.intercept_)

mae  = mean_absolute_error(y_test,prediction)
print("MAE:", mae)

print("X_train:")
print(X_train)

print("y_train:")
print(y_train)

print("X_test:")
print(X_test)

print("y_test:")
print(y_test)
