import glob
import os

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import r2_score, root_mean_squared_error, mean_absolute_error
from sklearn.model_selection import train_test_split

#Carga de dataset y split (identico al usado en el entrenamiento)
df = pd.read_csv('concrete/concrete_data.csv')

y = df['concrete_compressive_strength']
X = df.drop('concrete_compressive_strength', axis=1)
X_train,X_test,y_train,y_test = train_test_split(X, y, test_size=0.20, random_state=42)

#Buscar todos los modelos guardados (incluye subcarpetas)
rutas = sorted(glob.glob('concrete/models/**/*.joblib', recursive=True))
print(f'Archivos encontrados: {len(rutas)}')

#Metricas de cada arbol de decision sobre el mismo train y el mismo test
filas = []
for ruta in rutas:
    modelo = joblib.load(ruta)

    #Solo se evaluan arboles de decision
    if not isinstance(modelo, DecisionTreeRegressor):
        print(f'Omitido (no es arbol de decision): {ruta}')
        continue

    pred_train = modelo.predict(X_train)
    pred_test = modelo.predict(X_test)

    hojas = int(((modelo.tree_.children_left == -1) & (modelo.tree_.children_right == -1)).sum())
    profundidad = modelo.tree_.max_depth

    tr_r2 = r2_score(y_train, pred_train)
    tr_rmse = root_mean_squared_error(y_train, pred_train)
    tr_mae = mean_absolute_error(y_train, pred_train)
    test_r2 = r2_score(y_test, pred_test)
    test_rmse = root_mean_squared_error(y_test, pred_test)
    test_mae = mean_absolute_error(y_test, pred_test)

    nombre = os.path.relpath(ruta, 'concrete/models').replace('\\', '/')

    #Resultados del modelo
    print(f'\n{nombre}')
    print(f'  random_state={modelo.get_params().get("random_state")}  hojas={hojas}  profundidad={profundidad}')
    print(f'  train: R2={tr_r2:.3f}  RMSE={tr_rmse:.3f}  MAE={tr_mae:.3f}')
    print(f'  test : R2={test_r2:.3f}  RMSE={test_rmse:.3f}  MAE={test_mae:.3f}')

    filas.append({
        'modelo': nombre,
        'random_state': modelo.get_params().get('random_state'),
        'hojas': hojas,
        'profundidad': profundidad,
        'tr_r2': tr_r2,
        'tr_rmse': tr_rmse,
        'tr_mae': tr_mae,
        'test_r2': test_r2,
        'test_rmse': test_rmse,
        'test_mae': test_mae,
    })

#Comparacion de rendimiento: MAE resaltada, R2 y RMSE
tabla = pd.DataFrame(filas).sort_values('test_mae').reset_index(drop=True)
pos = np.arange(len(tabla))

fig, ejes = plt.subplots(1, 3, figsize=(19, 6), sharey=True,
                         gridspec_kw={'width_ratios': [1.3, 1, 1]})

paneles = [(ejes[0], 'tr_mae', 'test_mae', '#f4a3a3', '#d62728'),
           (ejes[1], 'tr_r2', 'test_r2', '#9ecae1', '#1f77b4'),
           (ejes[2], 'tr_rmse', 'test_rmse', '#fdd0a2', '#e6550d')]

for ax, col_tr, col_te, color_tr, color_te in paneles:
    ax.barh(pos - 0.2, tabla[col_tr], height=0.4, color=color_tr, label='train')
    barras = ax.barh(pos + 0.2, tabla[col_te], height=0.4, color=color_te, label='test')
    ax.bar_label(barras, fmt='%.3f', padding=3, fontsize=8)
    ax.grid(axis='x', alpha=0.3)

#MAE: metrica principal, resaltada
ejes[0].set_facecolor('#fff2f2')
ejes[0].set_title('MAE (MPa) - metrica principal', fontweight='bold', color='#b22222',
                  bbox=dict(facecolor='white', edgecolor='#b22222', boxstyle='round,pad=0.3'))
ejes[0].legend(loc='lower right')

ejes[1].set_title('R2')
ejes[2].set_title('RMSE (MPa)')

ejes[0].set_yticks(pos)
ejes[0].set_yticklabels(tabla['modelo'])
ejes[0].set_ylim(len(tabla) - 0.5, -0.5)

ejes[0].set_xlim(0, ejes[0].get_xlim()[1] * 1.1)
ejes[1].set_xlim(0, 1)
ejes[2].set_xlim(0, ejes[2].get_xlim()[1] * 1.1)

fig.suptitle('Comparacion de rendimiento de los modelos (ordenados por MAE de test)')
fig.tight_layout()
fig.savefig('concrete/plots/modelos_comparacion.png', dpi=150)


#Plotear la comparativa de predicciones y datos reales en el mejor modelo

dt = joblib.load("concrete\models\Part_90\DecisionTree90_1.joblib")

indices = np.arange(len(y_test))
y_pred_train = dt.predict(X_train)
y_pred_test = dt.predict(X_test)


plt.figure(figsize=(35,16))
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

plt.savefig('concrete/plots/bestmodel_preds.png')
