import pandas as pd
import matplotlib.pyplot as plt

#Carga de dataset
df = pd.read_csv('concrete/concrete_data.csv')
print(df.head(5))

#1030 instancias
#8 varibales entrada (kg/m^3) (day)
#1 variable salida  (Mpa) <- unidad de presion y resistencia

import seaborn as sns

#Matriz de correlación
plt.figure(figsize=(11,11))
sns.heatmap(df.corr(), annot=True, linewidth=2)
plt.title("Correlación entre variables")
plt.savefig('concrete/plots/corr_matrix.png')

#Plots entre pares
sns.pairplot(df,markers="h")
plt.savefig('concrete/plots/pairplot.png')

#3 variables presentan correlacion con la resistencia
# Age: 0.33
# Superplasticizer: 0.37
# Cement: 0.5 

#El problema no tiene una solución lineal y guarda una relación compleja o exponencial

#Modelado con DecisiónTree
from sklearn.tree import DecisionTreeRegressor
from scipy.stats import randint
from sklearn.model_selection import train_test_split, RandomizedSearchCV

rf = DecisionTreeRegressor(random_state=65)

#Split
y = df['concrete_compressive_strength']
X = df.drop('concrete_compressive_strength',axis=1)

X_train,X_test,y_train,y_test = train_test_split(X,y, test_size=0.20, random_state=42, shuffle = True)
print('The shapes of X_train = {0}, y_train = {1}, X_test = {2},y_test = {3}'.format(X_train.shape,y_train.shape,X_test.shape,y_test.shape))

#Random Search 
param_dist = {                                 
    'criterion': ['squared_error','absolute_error','poisson'],
    'splitter': ['best','random'],
    'max_depth': list(range(2,20)),
    'min_samples_split': randint(2,20),
    'min_samples_leaf': randint(1,15),
    'max_features': ['sqrt','log2', None]
}

# Configurar
random_search = RandomizedSearchCV(
    estimator=rf,
    param_distributions=param_dist,
    n_iter=40,  # Number of random combinations to try
    cv=5,  # 5-fold cross-validation
    scoring='neg_mean_squared_error',
    n_jobs=-1,  # Use all available CPU cores
    random_state=65,
    error_score='raise'
)

random_search.fit(X_train, y_train)
print('Mejores Hiperparametros:', random_search.best_params_)

#Guardar modelo
import joblib

joblib.dump(random_search.best_estimator_,'concrete/models/DecisionTree.joblib')


#Predicciones
from sklearn.metrics import r2_score, root_mean_squared_error, mean_absolute_error

y_pred_train = random_search.predict(X_train)
y_pred_test = random_search.predict(X_test)

print('R2 score - train data: ',r2_score(y_train,y_pred_train))
print('rmse score -  train data: ',root_mean_squared_error(y_train,y_pred_train))
print('mae score - train data:', mean_absolute_error(y_train,y_pred_train))
print()
print('R2 score - test data: ',r2_score(y_test,y_pred_test))
print('rmse score - test data. ',root_mean_squared_error(y_test,y_pred_test))
print('mae score - train data:', mean_absolute_error(y_test,y_pred_test))







