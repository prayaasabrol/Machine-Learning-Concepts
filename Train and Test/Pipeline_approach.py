from sklearn.pipeline import Pipeline
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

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

pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LinearRegression())
])

pipeline.fit(X_train, y_train)
print("Mean:", pipeline.named_steps["scaler"].mean_)
print("Std:", pipeline.named_steps["scaler"].scale_)
prediction = pipeline.predict(X_test)

print("Prediction:", prediction)