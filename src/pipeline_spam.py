"""
pipeline_spam.py
================================================================================
Clasificador de correos SPAM / HAM con un Pipeline de scikit-learn:

        texto del correo  ->  TfidfVectorizer  ->  MultinomialNB  ->  spam / ham

Autor : José Andrés Acevedo Fallas
Curso : Paradigmas de Programación — Caso práctico #3

Entrada : data/correos_simulados.csv  (columnas: label, message)
Salida  : métricas en consola y el modelo entrenado en models/spam_pipeline.joblib

================================================================================
"""

import os

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

# Semilla fija: la división de datos y los folds son siempre iguales (resultados reproducibles)
SEMILLA = 42
RUTA_DATOS = "data/correos_simulados.csv"
RUTA_MODELO = "models/spam_pipeline.joblib"

# Palabras vacías en español. scikit-learn solo trae la lista en inglés.
# Son palabras muy frecuentes ("de", "la", "que") que no ayudan a distinguir spam de ham.
# Van sin tildes porque el vectorizador elimina los acentos antes de comparar.
STOP_WORDS_ES = """a al algo algunas algunos ante antes como con contra cual cuando de del desde donde
durante e el ella ellas ellos en entre era eran es esa esas ese eso esos esta estaba estan estar este
esto estos fue fueron ha han hasta hay la las le les lo los mas me mi mis muy nada ni no nos nosotros
o os otra otro para pero poco por porque que quien se sea ser si sin sobre son su sus tambien te tu
tus un una uno unos y ya yo""".split()


# ------------------------------------------------------------------------------
# 1. Cargar los datos
# ------------------------------------------------------------------------------
def cargar_datos(ruta=RUTA_DATOS):
    """
    Lee el CSV y devuelve X (textos) e y (etiquetas numéricas).
    Se usa 1 = spam (la clase que interesa detectar) y 0 = ham. Con etiquetas
    numéricas, métricas como F1 o ROC-AUC saben cuál es la clase positiva.
    """
    df = pd.read_csv(ruta)
    X = df["message"]
    y = (df["label"] == "spam").astype(int)
    print(f"Correos: {len(df)} | spam: {y.sum()} ({y.mean():.1%}) | ham: {(y == 0).sum()}")
    return X, y


# ------------------------------------------------------------------------------
# 2. Construir el pipeline
#    El Pipeline une el vectorizador y el clasificador en un solo objeto.
#    Así el vocabulario TF-IDF se aprende SOLO con los datos de entrenamiento
#    (en cada fold de la validación cruzada también), lo que evita la fuga
#    de información (data leakage) hacia los datos de prueba.
# ------------------------------------------------------------------------------
def construir_pipeline():
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True,           # "GRATIS" y "gratis" cuentan como la misma palabra
            strip_accents="unicode",  # elimina tildes: robustez ante errores de escritura
            stop_words=STOP_WORDS_ES, # descarta palabras vacías
            ngram_range=(1, 2),       # palabras sueltas y pares ("será suspendida")
            min_df=2,                 # ignora términos que aparecen en un solo correo (ruido)
            max_features=5000,        # tamaño máximo del vocabulario
            sublinear_tf=True,        # 1 + log(tf): repetir una palabra no la vuelve 10x más importante
        )),
        ("clf", MultinomialNB(alpha=1.0)),  # Naive Bayes multinomial; alpha = suavizado de Laplace
    ])


# ------------------------------------------------------------------------------
# 3. Validación cruzada estratificada (5 folds)
#    Entrena con 4/5 del entrenamiento y valida con 1/5, rotando 5 veces.
#    "Estratificada": cada fold conserva la proporción spam/ham.
# ------------------------------------------------------------------------------
def validacion_cruzada(pipeline, X_train, y_train):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMILLA)
    res = cross_validate(pipeline, X_train, y_train, cv=cv,
                         scoring=["accuracy", "precision", "recall", "f1", "roc_auc"])
    for m in ["accuracy", "precision", "recall", "f1", "roc_auc"]:
        s = res[f"test_{m}"]
        print(f"  {m:10s}: {s.mean():.4f} ± {s.std():.4f}")


# ------------------------------------------------------------------------------
# 4. Búsqueda de hiperparámetros (GridSearchCV)
#    Prueba todas las combinaciones con validación cruzada y se queda con la de
#    mayor F1 de spam. Se optimiza F1 y no accuracy porque las clases están
#    desbalanceadas (decir siempre "ham" ya daría ~84 % de accuracy).
# ------------------------------------------------------------------------------
def ajustar_hiperparametros(pipeline, X_train, y_train):
    rejilla = {
        "clf__alpha": [0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0],  # intensidad del suavizado
        "tfidf__max_features": [1000, 3000, 5000, None],     # tamaño del vocabulario
        "tfidf__ngram_range": [(1, 1), (1, 2)],               # solo palabras vs. palabras + pares
    }
    grid = GridSearchCV(pipeline, rejilla, scoring="f1", n_jobs=-1, refit=True,
                        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMILLA))
    grid.fit(X_train, y_train)
    print(f"  Mejores hiperparámetros: {grid.best_params_}")
    print(f"  Mejor F1 en validación cruzada: {grid.best_score_:.4f}")
    return grid.best_estimator_  # ya reentrenado con todo el conjunto de entrenamiento


# ------------------------------------------------------------------------------
# 5. Evaluación final en el conjunto de prueba
#    El 20 % de prueba no se usó para entrenar ni para elegir hiperparámetros:
#    es la estimación honesta del rendimiento con correos nuevos.
# ------------------------------------------------------------------------------
def evaluar(modelo, X_test, y_test):
    y_pred = modelo.predict(X_test)
    y_proba = modelo.predict_proba(X_test)[:, 1]  # columna 1 = probabilidad de spam
    print(classification_report(y_test, y_pred, target_names=["ham", "spam"], digits=4))
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    print(f"  Matriz de confusión: TN={tn}  FP={fp}  FN={fn}  TP={tp}")
    print(f"  FP = correos legítimos enviados a spam | FN = spam que llegó a la bandeja")
    print(f"  AUC-ROC: {roc_auc_score(y_test, y_proba):.4f}")


# ------------------------------------------------------------------------------
# 6. Interpretación: palabras que más pesan en la decisión
#    MultinomialNB guarda log P(término | clase). La diferencia entre spam y ham
#    indica cuánto empuja cada término hacia una u otra clase.
# ------------------------------------------------------------------------------
def palabras_influyentes(modelo, n=10):
    nombres = modelo.named_steps["tfidf"].get_feature_names_out()
    log_prob = modelo.named_steps["clf"].feature_log_prob_
    diferencia = log_prob[1] - log_prob[0]          # fila 1 = spam, fila 0 = ham
    print("  Indican SPAM:", ", ".join(nombres[np.argsort(diferencia)[-n:][::-1]]))
    print("  Indican HAM :", ", ".join(nombres[np.argsort(diferencia)[:n]]))


# ------------------------------------------------------------------------------
# 7. Uso del modelo con correos nuevos
# ------------------------------------------------------------------------------
def clasificar(modelo, correos, umbral=0.5):
    """Devuelve (etiqueta, probabilidad de spam) para cada correo."""
    probabilidades = modelo.predict_proba(correos)[:, 1]
    return [("SPAM" if p >= umbral else "HAM", p) for p in probabilidades]


def main():
    print("1. Carga de datos")
    X, y = cargar_datos()

    # División estratificada 80 / 20: el conjunto de prueba se guarda aparte
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=SEMILLA)
    print(f"   Entrenamiento: {len(X_train)} | Prueba: {len(X_test)}")

    print("\n2. Validación cruzada del pipeline base")
    pipeline = construir_pipeline()
    validacion_cruzada(pipeline, X_train, y_train)

    print("\n3. Búsqueda de hiperparámetros")
    modelo = ajustar_hiperparametros(pipeline, X_train, y_train)

    print("\n4. Evaluación final en el conjunto de prueba")
    evaluar(modelo, X_test, y_test)

    print("\n5. Palabras más influyentes")
    palabras_influyentes(modelo)

    # Se guarda el pipeline completo (vectorizador + clasificador) en un solo archivo
    os.makedirs(os.path.dirname(RUTA_MODELO), exist_ok=True)
    joblib.dump(modelo, RUTA_MODELO)
    print(f"\n6. Modelo guardado en {RUTA_MODELO}")

    print("\n7. Clasificación de correos nuevos")
    nuevos = [
        "Felicidades! Ganaste un iPhone, reclama tu premio gratis en http://premios-x7.xyz",
        "Hola profe, adjunto el informe del caso práctico y el enlace al repositorio.",
        "Estimado cliente, su cuenta será suspendida. Verifique su contraseña en http://secure-login-a1.top",
        "Felicidades María, por tu compra ganaste un cupón de 15% de descuento en Librería Central.",
    ]
    for texto, (etiqueta, p) in zip(nuevos, clasificar(modelo, nuevos)):
        print(f"  [{etiqueta:4s}] P(spam)={p:6.1%} | {texto}")


if __name__ == "__main__":
    main()
