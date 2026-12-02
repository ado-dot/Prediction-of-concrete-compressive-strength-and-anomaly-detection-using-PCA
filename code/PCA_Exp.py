import numpy as np
import pandas as pd

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

def detectar_anomalias(X_train, compose, percentile):
    scaler = StandardScaler().fit(X_train)
    Z_train = scaler.transform(X_train)

    pca = PCA().fit(Z_train)
    acumulada = np.cumsum(pca.explained_variance_ratio_)
    k = int(np.searchsorted(acumulada, compose) + 1)
    assert 0 < k < pca.n_components_, f'k={k} no trunca nada'

    scores = pca.transform(Z_train)
    scores[:, k:] = 0.0
    err = np.sum((Z_train - pca.inverse_transform(scores)) ** 2, axis=1)

    umbral = np.percentile(err, percentile)
    return err > umbral, k, err


def pca_anomalies_detection(df, compose, percentile):
    #Split
    y = df['concrete_compressive_strength']
    X = df.drop('concrete_compressive_strength',axis=1)

    X_train,X_test,y_train,y_test = train_test_split(X,y, test_size=0.20, random_state=42)

    #Escalador + PCA + umbral (solo con el train)
    anomalias_train, k, err_train = detectar_anomalias(X_train, compose, percentile)
    umbral = np.percentile(err_train, percentile)

    print(f'\nError de reconstruccion (train): min={err_train.min():.4f} '
        f'mediana={np.median(err_train):.4f} max={err_train.max():.4f}')
    print(f'\nComponentes retenidos: k={k}')
    print(f'Umbral (p{percentile} del error en train): {umbral:.4f}')
    print(f'Anomalias en train: {anomalias_train.sum()} de {len(err_train)}')

    resumen = X_train[anomalias_train].copy()
    resumen['error_reconstruccion'] = err_train[anomalias_train]
    print(resumen.sort_values('error_reconstruccion', ascending=False)
        .round(2).to_string())

    #Devolución
    mask_ok = ~anomalias_train

    X_train_limpio = X_train[mask_ok].copy()
    y_train_limpio = y_train[mask_ok].copy()
    
    return X_train_limpio,X_test,y_train_limpio,y_test
