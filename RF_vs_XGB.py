#Import libraries

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs


#Generate Data
X,y = make_blobs(n_samples=400, n_features=2,centers=2, cluster_std=4.0)

#First Data Visualization :
plt.scatter(X[:,0], X[:,1], c=y)
plt.xlabel("Transaction Amount")
plt.ylabel("Transaction Time")
plt.show()

#Split Data
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.33)
 
#Build and train Random Forest
from sklearn.ensemble import RandomForestClassifier
model = RandomForestClassifier()
model.fit(X_train, y_train)

#Build and Train XGBoost
from xgboost import XGBClassifier 
model = XGBClassifier()
model.fit(X_train,y_train)

#Test model Random Forest
X_test_pred_RF = model.predict(X_test)

#Accuracy
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
print(accuracy_score(y_test,X_test))
print(confusion_matrix(y_test,X_test_pred_RF))


#Test model XGB
X_test_pred_XGB = model.predict(X_test)
print(accuracy_score(y_test,X_test_pred_XGB))
print(confusion_matrix(y_test,X_test_pred_XGB))


