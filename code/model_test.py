import joblib

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import r2_score, root_mean_squared_error, mean_absolute_error
from sklearn.model_selection import train_test_split

#Cargar dataset y dividir
df = pd.read_csv('Concrete/concrete_data.csv')

y = df['concrete_compressive_strength']
X = df.drop('concrete_compressive_strength',axis=1)
X_train,X_test,y_train,y_test = train_test_split(X,y, test_size=0.20, random_state=42, shuffle = True)
print('The shapes of X_train = {0}, y_train = {1}, X_test = {2},y_test = {3}'.format(X_train.shape,y_train.shape,X_test.shape,y_test.shape))

indices = np.arange(len(y_test))

#Cargar modelo
random_forest = joblib.load("concrete/models/DecisionTree.joblib")
print(random_forest.get_params())

#Predicciones y metricas
y_pred_train = random_forest.predict(X_train)
y_pred_test = random_forest.predict(X_test)

print('R2 score - train data: ',r2_score(y_train,y_pred_train))
print('rmse score -  train data: ',root_mean_squared_error(y_train,y_pred_train))
print('mae score - train data:', mean_absolute_error(y_train,y_pred_train))
print()
print('R2 score - test data: ',r2_score(y_test,y_pred_test))
print('rmse score - test data. ',root_mean_squared_error(y_test,y_pred_test))
print('mae score - train data:', mean_absolute_error(y_test,y_pred_test))


#Plotear la comparativa de predicciones y datos reales
plt.figure(figsize=(10, 5))

plt.scatter(indices, y_test, color="tab:blue", label="y_test (Real)", alpha=0.85)
plt.plot(indices, y_test, color="tab:blue",alpha=0.35)

plt.scatter(indices, y_pred_test, color="tab:orange", label="y_pred (Predicho)", alpha=0.85)
plt.plot(indices, y_pred_test, color="tab:orange", alpha=0.45)

plt.title("Comparación de y_test vs. y_pred")
plt.xlabel("Índice de muestra (test)")
plt.ylabel("Valor de la variable objetivo")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.4)
plt.tight_layout()
plt.show()