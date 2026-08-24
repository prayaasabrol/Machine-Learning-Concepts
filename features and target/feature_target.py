import numpy as np
from sklearn.linear_model import LinearRegression
#Features
X = np.array([[1],[2],[3],[4],[5]])
#target
y = np.array([40,45,50,60,65])

#create model
model = LinearRegression()

#Train Model
model.fit(X,y)

#Make Prediction
prediction = model.predict([[6]])

print("Predcition:",prediction)
print("weight:",model.coef_)
print("bias:",model.intercept_)