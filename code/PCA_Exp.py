import numpy as np
import pandas as pd

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


def pca_anomalies_detection(df, compose, percentile):

    #Split
    y = df['concrete_compressive_strength']
    X = df.drop('concrete_compressive_strength',axis=1)

    X_train,X_test,y_train,y_test = train_test_split(X,y, test_size=0.20, random_state=42)

    #Scaler
    scaler = StandardScaler().fit(X_train)
    Z_train = scaler.transform(X_train)

    #PCA 
    pca = PCA().fit(Z_train)
    varianza = pca.explained_variance_ratio_
    acumulada = np.cumsum(varianza)
    k = int(np.searchsorted(acumulada, compose) + 1)

    # Proyeccion 
    scores_train = pca.transform(Z_train)

    # Reconstruccion usando solo los k primeros 
    scores_k = scores_train.copy()
    scores_k[:, k:] = 0.0
    Z_train_rec = pca.inverse_transform(scores_k)
    assert 0 < k < pca.n_components_, f'k={k} no trunca nada'

    #Error de reconstrucción
    err_train = np.sum((Z_train - Z_train_rec) ** 2, axis=1)

    print(f'\nError de reconstruccion (train): min={err_train.min():.4f} '
        f'mediana={np.median(err_train):.4f} max={err_train.max():.4f}')

    #Detección de anomalias
    umbral = np.percentile(err_train,  percentile)
    anomalias_train = err_train > umbral

    print(f'\nUmbral (p{percentile} del error en train): {umbral:.4f}')
    print(f'Anomalias en train: {anomalias_train.sum()} de {len(err_train)}')

    resumen = X_train[anomalias_train].copy()
    resumen['error_reconstruccion'] = err_train[anomalias_train]
    print(resumen.sort_values('error_reconstruccion', ascending=False)
        .round(2).to_string())

    #Devolución 
    mask_ok = ~anomalias_train

    X_train_limpio = X_train[mask_ok].copy()
    y_train_limpio = y_train[mask_ok].copy()

    # Guardas contra desalineaciones silenciosas
    assert len(X_train_limpio) == len(y_train_limpio), 'X e y quedaron desalineados'
    assert X_train_limpio.index.equals(y_train_limpio.index), 'índices distintos entre X e y'
    assert anomalias_train.sum() + len(X_train_limpio) == len(X_train), 'se perdieron filas'
    assert not X_train_limpio.index.isin(X_train.index[anomalias_train]).any(), 'quedó una anomalía'

    return X_train_limpio,X_test,y_train_limpio,y_test


