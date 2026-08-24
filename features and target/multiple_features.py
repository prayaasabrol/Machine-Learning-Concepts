"""import numpy as np
from sklearn.linear_model import LinearRegression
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

#model
model = LinearRegression()
model.fit(X,y)

print("weight:",model.coef_)
print("bias:",model.intercept_)

new_house = np.array([[1200,3,5]])
prediction = model.predict(new_house)

print("Predicted price:",prediction)"""

#one-hot encode
from sklearn.preprocessing import OneHotEncoder

encoder = OneHotEncoder()
education = [
    ["Bachelor's"],
    ["Master's"],
    ["PhD"],
    ["Bachelor's"]
]

encoded = encoder.fit_transform(education)

print(encoded.toarray())

# Missing Values
"""from sklearn.impute import SimpleImputer

imputer = SimpleImputer(strategy="median")
X_clean = imputer.fit_transform(X)
"""