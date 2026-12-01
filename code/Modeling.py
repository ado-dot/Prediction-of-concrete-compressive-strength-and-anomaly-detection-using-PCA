import numpy as np
import pandas as pd
import joblib

from sklearn.tree import DecisionTreeRegressor
from scipy.stats import randint
from sklearn.model_selection import RandomizedSearchCV, cross_val_score

from PCA_Exp import pca_anomalies_detection

RANDOM = 90
COMPOSE, PERCENTILE = 0.95, 94.5

#Carga de dataset y detección de anomalias
df = pd.read_csv('concrete/concrete_data.csv')

X_train,X_test,y_train,y_test = pca_anomalies_detection(df, COMPOSE, PERCENTILE)
print('The shapes of X_train = {0}, y_train = {1}, X_test = {2},y_test = {3}'.format(X_train.shape,y_train.shape,X_test.shape,y_test.shape))

#Modelado con Arbol de decisión
params = {                                 
    'criterion': 'squared_error',
    'splitter': 'best',
    'max_depth': 18,
    'min_samples_split': 10,
    'min_samples_leaf': 4,
    'max_features': None,
    'random_state': RANDOM
}

dt = DecisionTreeRegressor(**params)
#Validación cruzada de 5 pliegues (usando R² como métrica por defecto)
scores = cross_val_score(dt, X_train, y_train, cv=5, scoring='neg_mean_absolute_error')

print(f'MAE en cada pliegue: {scores}')
print(f'MAE promedio: {np.mean(scores):.4f} (+/- {np.std(scores):.4f})')

dt.fit(X_train, y_train)

#Guardar modelo

joblib.dump(dt,'concrete/models/DecisionTree95_5.joblib')

#Predicciones
from sklearn.metrics import r2_score, root_mean_squared_error, mean_absolute_error
from sklearn.model_selection import RepeatedKFold
from PCA_Exp import detectar_anomalias

#Resumen de 15 particiones (5 pliegues x 3 repeticiones) con media y DE
filas = []
for i, (tr, va) in enumerate(RepeatedKFold(n_splits=5, n_repeats=3, random_state=RANDOM).split(X_train)):
    X_tr, y_tr = X_train.iloc[tr], y_train.iloc[tr]
    X_va, y_va = X_train.iloc[va], y_train.iloc[va]

    #Detección de anomalías SOLO con el train del pliegue
    anomalias, k, _ = detectar_anomalias(X_tr, COMPOSE, PERCENTILE)
    modelo = DecisionTreeRegressor(**params).fit(X_tr[~anomalias], y_tr[~anomalias])

    pred_va = modelo.predict(X_va)
    pred_tr = modelo.predict(X_tr) 

    filas.append({
        'repeticion': i // 5 + 1,
        'pliegue': i % 5 + 1,
        'componentes': k,
        'excluidos': int(anomalias.sum()),
        'pct_excluido': 100 * anomalias.mean(),
        'val_mae': mean_absolute_error(y_va, pred_va),
        'val_rmse': root_mean_squared_error(y_va, pred_va),
        'val_r2': r2_score(y_va, pred_va),
        'tr_mae': mean_absolute_error(y_tr, pred_tr),
        'tr_rmse': root_mean_squared_error(y_tr, pred_tr),
        'tr_r2': r2_score(y_tr, pred_tr),
    })

tabla = pd.DataFrame(filas)
resumen = tabla.agg(['mean', 'std']).T

print(f'\nResumen de {len(tabla)} particiones (media +/- DE)')
for col, nombre in [('componentes', 'Componentes retenidos'),
                    ('excluidos', 'Filas excluidas'),
                    ('pct_excluido', 'Porcentaje excluido'),
                    ('val_mae', 'MAE validacion'),
                    ('val_rmse', 'RMSE validacion'),
                    ('val_r2', 'R2 validacion'),
                    ('tr_mae', 'MAE entrenamiento'),
                    ('tr_rmse', 'RMSE entrenamiento'),
                    ('tr_r2', 'R2 entrenamiento')]:
    print(f'  {nombre:<22s}: {resumen.loc[col,"mean"]:7.3f} +/- {resumen.loc[col,"std"]:6.3f}')
