# Clasificador de correos spam / ham con Machine Learning

**Caso práctico #3 — Aplicación del concepto de Machine Learning**
José Andrés Acevedo Fallas · Paradigmas de Programación

Pipeline supervisado de scikit-learn que clasifica correos electrónicos en español como **spam** (no deseado) o **ham** (legítimo):

```
texto del correo → TfidfVectorizer (palabras + bigramas) → MultinomialNB → P(spam) → decisión
```

## Resultados (conjunto de prueba: 1.080 correos nunca vistos)

| Modelo | Accuracy | Precisión (spam) | Recall (spam) | F1 (spam) |
|---|---|---|---|---|
| Siempre «ham» (línea base) | 0.842 | 0.000 | 0.000 | 0.000 |
| Filtro por palabras clave | 0.849 | 0.524 | 0.509 | 0.516 |
| Naive Bayes (sin ajustar) | 0.981 | 0.987 | 0.889 | 0.935 |
| **Naive Bayes (ajustado con GridSearchCV)** | **0.982** | **0.987** | **0.901** | **0.942** |

- Mejores hiperparámetros: `alpha = 0.01`, `max_features = 3000`, `ngram_range = (1, 2)`.
- Matriz de confusión: 907 TN · 2 FP · 17 FN · 154 TP.
- De los 19 errores, 15 corresponden a correos con la etiqueta mal marcada (ruido humano simulado a propósito); frente a la etiqueta verdadera el F1 es 0.987.

## Datos

- **Por defecto:** 5.400 correos simulados en español (`src/generar_datos.py`), con un 15.9 % de spam, 8 tipos de spam (premios, phishing, productos, inversiones, préstamos, empleo falso, spam disfrazado y cuentas comprometidas) y 6 tipos de correo legítimo. Incluye casos difíciles, ofuscación (`gr@tis`, `pr3mio`) y un 1 % de etiquetas invertidas.
- **Alternativa real:** [SMS Spam Collection (UCI)](https://archive.ics.uci.edu/dataset/228/sms+spam+collection), 5.574 SMS en inglés. Se descarga automáticamente con `--fuente uci`.

## Estructura

```
spam-classifier-ml/
├── data/                      dataset simulado (se regenera automáticamente)
├── models/                    pipeline entrenado (.joblib)
├── notebooks/
│   └── spam_classification.ipynb   versión paso a paso para Google Colab
├── reports/
│   ├── figuras/               todas las gráficas del informe
│   ├── resultados_simulado.json    métricas completas
│   └── salida_ejecucion.txt   salida de la terminal
├── src/
│   ├── generar_datos.py       simulación del buzón de correo
│   └── train_spam_pipeline.py pipeline completo (EDA → evaluación → interpretación)
├── requirements.txt
└── README.md
```

## Ejecución

```bash
pip install -r requirements.txt
python src/generar_datos.py                      # opcional: el pipeline lo genera si no existe
python src/train_spam_pipeline.py                # datos simulados (≈ 30 s)
python src/train_spam_pipeline.py --fuente uci   # SMS Spam Collection (requiere internet)
```

En **Google Colab**: abra `notebooks/spam_classification.ipynb`, coloque la URL de este repositorio en la primera celda y ejecute todas las celdas.

## Usar el modelo entrenado

```python
import joblib
modelo = joblib.load("models/spam_nb_simulado.joblib")
p = modelo.predict_proba(["Su cuenta será suspendida, verifique su clave en http://..."])[:, 1]
print(f"P(spam) = {p[0]:.1%}")
```

## Etapas del pipeline

1. Análisis exploratorio (desbalance de clases, longitud, enlaces, mayúsculas, dígitos).
2. División estratificada 80/20 con semilla fija (reproducible).
3. Líneas base: clase mayoritaria y filtro por reglas.
4. Validación cruzada estratificada de 5 folds.
5. GridSearchCV: 56 combinaciones × 5 folds, optimizando F1 de spam.
6. Evaluación final: reporte, matriz de confusión, ROC, Precisión–Recall y análisis del umbral.
7. Curva de aprendizaje.
8. Interpretabilidad: términos más influyentes y explicación de predicciones individuales.
9. Análisis de errores y guardado del modelo.
