# Clasificación de defectos en recubrimientos industriales mediante CNN

## Descripción del proyecto

Este proyecto explora el uso de redes neuronales convolucionales (CNN) para la clasificación automática de defectos superficiales en recubrimientos industriales mediante imágenes RGB.

Se implementan y comparan diferentes configuraciones de una CNN con el propósito de comprender cómo influyen distintas decisiones de arquitectura, regularización y optimización en el desempeño del modelo.

El proyecto hace parte de un proceso de aprendizaje y experimentación en Deep Learning, con una posible aplicación en sistemas de inspección visual de recubrimientos industriales.

## Objetivo

Desarrollar y evaluar modelos de redes neuronales convolucionales capaces de clasificar diferentes tipos de defectos presentes en superficies pintadas.

Adicionalmente, estudiar el efecto de diferentes estrategias de entrenamiento sobre el rendimiento, la capacidad de generalización y la identificación individual de cada categoría de defecto.

## Clases de clasificación

El modelo trabaja con cuatro categorías de defectos:

| Clase | Descripción |
|---|---|
| `SCRATCH` | Rayaduras o arañazos en la superficie. |
| `SOLVENTPOP` | Defectos asociados a la aparición de pequeñas ampollas o poros relacionados con el solvente. |
| `SAG` | Descolgamiento o escurrimiento de pintura. |
| `ORANGEPEEL` | Textura superficial irregular similar a la cáscara de naranja. |

## Tecnologías utilizadas

- Python
- TensorFlow
- Keras
- Keras Tuner
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Jupyter Notebook
- Visual Studio Code

## Arquitectura y experimentos

Se implementaron cuatro experimentos para estudiar diferentes aspectos del entrenamiento de redes neuronales convolucionales.

### 1. CNN original (Baseline)

Arquitectura secuencial compuesta por tres bloques convolucionales con filtros de 32, 64 y 128, capas de agrupamiento (MaxPooling), una capa densa de 128 neuronas, Dropout y una capa de salida Softmax para la clasificación multiclase.

### 2. CNN con regularización L1

Se incorpora regularización L1 en los pesos de las capas para estudiar su efecto sobre la complejidad del modelo, el sobreajuste (*overfitting*) y la capacidad de generalización.

### 3. Búsqueda de Learning Rate

Se utiliza Keras Tuner mediante una búsqueda aleatoria (*Random Search*) para explorar diferentes valores de tasa de aprendizaje.

La búsqueda utiliza `val_accuracy` como métrica objetivo y permite identificar una configuración de aprendizaje según el desempeño obtenido durante la validación.

### 4. CNN con Functional API

Se implementa una arquitectura equivalente a la CNN original utilizando la API funcional de Keras.

Este experimento permite explorar otra forma de construir modelos y representar sus conexiones, manteniendo una arquitectura comparable con el modelo secuencial original.

## Preprocesamiento

- Redimensionamiento de imágenes a 224 × 224 píxeles.
- Normalización de valores de píxeles mediante una capa `Rescaling(1./255)`.
- Organización de los datos en conjuntos de entrenamiento y validación.
- Clasificación multiclase mediante etiquetas enteras.
- Función de pérdida `sparse_categorical_crossentropy`.
- Función de activación Softmax en la capa de salida.

## Evaluación

Los modelos se evaluaron utilizando las siguientes métricas:

- Accuracy de entrenamiento.
- Accuracy de validación.
- Loss de entrenamiento.
- Loss de validación.
- Precision por clase.
- Recall por clase.
- F1-score por clase.
- Matrices de confusión.
- Falsos positivos (FP).
- Falsos negativos (FN).

Se generaron gráficas de Accuracy y Loss para analizar el comportamiento del aprendizaje durante las épocas de entrenamiento e identificar posibles comportamientos de sobreajuste.

## Resultados experimentales

Los cuatro modelos fueron evaluados sobre un conjunto de validación de 233 imágenes, distribuidas de la siguiente manera:

| Clase | Cantidad de imágenes | Porcentaje |
|---|---:|---:|
| `SCRATCH` | 80 | 34.33 % |
| `SOLVENTPOP` | 18 | 7.73 % |
| `SAG` | 119 | 51.07 % |
| `ORANGEPEEL` | 16 | 6.87 % |
| **Total** | **233** | **100 %** |

Se observa un desbalance entre las categorías, especialmente por la mayor representación de `SAG` y la menor cantidad de imágenes de `SOLVENTPOP` y `ORANGEPEEL`.

### Comparación global de los modelos

| Modelo | Épocas | Accuracy entrenamiento | Accuracy validación final | Mejor accuracy validación |
|---|---:|---:|---:|---:|
| CNN Original | 20 | 91.84 % | 84.12 % | 87.12 % |
| CNN L1 | 20 | 87.28 % | 84.98 % | 84.98 % |
| Best Learning Rate | 5 | 68.71 % | 80.26 % | 84.55 % |
| Functional API | 20 | 92.74 % | 85.41 % | 85.41 % |

El modelo CNN Original alcanzó su mejor accuracy de validación en la época 11, con un 87.12 %.

El modelo CNN con regularización L1 obtuvo un accuracy final de validación del 84.98 %, mientras que el modelo construido mediante Functional API alcanzó el mayor accuracy final de validación, con un 85.41 %.

El experimento de búsqueda de Learning Rate alcanzó un mejor accuracy de validación del 84.55 % durante la época 3.

**Nota:** para el modelo Best Learning Rate, la matriz de confusión corresponde a una evaluación con 197 aciertos de 233 imágenes (84.55 %), mientras que el accuracy registrado al finalizar la quinta época fue de 80.26 %. Esta diferencia debe interpretarse teniendo en cuenta la restauración de los mejores pesos mediante EarlyStopping.

### Desempeño por clase

La siguiente tabla presenta el F1-score obtenido por cada modelo para las cuatro categorías:

| Clase | CNN Original | CNN L1 | Best Learning Rate | Functional API |
|---|---:|---:|---:|---:|
| `SCRATCH` | 92.41 % | 94.81 % | 92.72 % | 95.42 % |
| `SOLVENTPOP` | 20.00 % | 28.57 % | 0.00 % | 27.27 % |
| `SAG` | 91.63 % | 91.77 % | 93.06 % | 92.11 % |
| `ORANGEPEEL` | 62.75 % | 66.67 % | 63.41 % | 73.17 % |

Los resultados muestran diferencias importantes entre las categorías:

- `SCRATCH` presenta un desempeño elevado en los cuatro modelos.
- `SAG` también obtiene resultados consistentes, con F1-score superiores al 91 %.
- `ORANGEPEEL` presenta un desempeño intermedio, con mejores resultados en Functional API.
- `SOLVENTPOP` es la categoría con mayores dificultades de clasificación en todos los experimentos.

### Análisis de las matrices de confusión

Las matrices de confusión permiten identificar los principales errores de clasificación.

**CNN Original**

- Identifica correctamente 73 de 80 imágenes `SCRATCH`.
- Identifica correctamente 3 de 18 imágenes `SOLVENTPOP`.
- Identifica correctamente 104 de 119 imágenes `SAG`.
- Identifica correctamente las 16 imágenes `ORANGEPEEL`.

Se observa una confusión importante de `SOLVENTPOP` con `ORANGEPEEL`, con 9 imágenes clasificadas incorrectamente en esta última categoría.

**CNN con regularización L1**

- Identifica correctamente 73 imágenes `SCRATCH`.
- Identifica correctamente 6 imágenes `SOLVENTPOP`.
- Identifica correctamente 106 imágenes `SAG`.
- Identifica correctamente 13 imágenes `ORANGEPEEL`.

La regularización L1 mejora el reconocimiento de `SOLVENTPOP` frente al modelo original, aunque todavía presenta dificultades para diferenciar esta categoría de `SAG` y `ORANGEPEEL`.

**CNN con Best Learning Rate**

- Identifica correctamente 70 imágenes `SCRATCH`.
- No identifica correctamente ninguna imagen `SOLVENTPOP`.
- Identifica correctamente 114 imágenes `SAG`.
- Identifica correctamente 13 imágenes `ORANGEPEEL`.

Este modelo obtiene el mayor número de aciertos en `SAG`, pero presenta una limitación importante al no reconocer imágenes de `SOLVENTPOP`.

**CNN con Functional API**

- Identifica correctamente 73 imágenes `SCRATCH`.
- Identifica correctamente 6 imágenes `SOLVENTPOP`.
- Identifica correctamente 105 imágenes `SAG`.
- Identifica correctamente 15 imágenes `ORANGEPEEL`.

Presenta el mejor F1-score para `ORANGEPEEL` y un desempeño elevado en `SCRATCH` y `SAG`. Sin embargo, mantiene dificultades para identificar `SOLVENTPOP`.

## Conclusiones

1. **El desempeño global no representa necesariamente el comportamiento individual de cada clase.** Aunque los cuatro modelos alcanzaron accuracies de validación superiores al 80 %, las métricas por categoría muestran diferencias importantes en su capacidad de identificación.

2. **`SOLVENTPOP` es el principal desafío de clasificación.** Los cuatro modelos presentan un F1-score bajo para esta categoría. El modelo Best Learning Rate no logró identificar correctamente ninguna de sus 18 imágenes de validación. Esto evidencia la necesidad de estudiar estrategias específicas para mejorar su reconocimiento.

3. **El desbalance del conjunto de datos es un factor relevante.** Las categorías `SAG` y `SCRATCH` representan aproximadamente el 85.4 % de las imágenes de validación, mientras que `SOLVENTPOP` y `ORANGEPEEL` tienen una representación considerablemente menor. Esta distribución puede influir en el aprendizaje y en el comportamiento de los clasificadores.

4. **La regularización L1 modifica el comportamiento del modelo, pero no resuelve por sí sola las dificultades de clasificación.** Aunque reduce la diferencia entre el accuracy de entrenamiento y validación respecto al modelo original, no consigue un desempeño satisfactorio en `SOLVENTPOP`.

5. **La Functional API alcanza el mayor accuracy final de validación.** Sin embargo, este resultado no implica que sea superior en todas las categorías. Su mejor resultado individual se observa en `ORANGEPEEL`, mientras que `SOLVENTPOP` continúa siendo una clase problemática.

6. **El sobreajuste debe considerarse durante el entrenamiento.** En los modelos entrenados durante 20 épocas se observan incrementos de `val_loss` respecto a sus valores mínimos, especialmente hacia el final del entrenamiento. Esto sugiere que es necesario estudiar estrategias de selección de épocas y regularización.

En general, los experimentos muestran que las CNN pueden aprender características relevantes para la clasificación de defectos superficiales a partir de imágenes RGB. Sin embargo, los resultados también evidencian limitaciones relacionadas con el desbalance de clases y la similitud entre determinadas categorías.

## Trabajo futuro

- Explorar regularización L2 y combinaciones L1 + L2.
- Evaluar técnicas de aumento de datos (*Data Augmentation*), especialmente para las clases minoritarias.
- Investigar estrategias de balanceo, como pesos por clase (*class weights*) y sobremuestreo.
- Analizar ejemplos individuales de `SOLVENTPOP` para identificar patrones visuales que dificultan su clasificación.
- Evaluar arquitecturas preentrenadas mediante Transfer Learning.
- Incorporar métricas adicionales y análisis de errores por imagen.
- Evaluar el modelo sobre un conjunto de prueba independiente.
- Explorar la integración de información UV y multiespectral para mejorar la caracterización de defectos que no se distinguen adecuadamente mediante RGB.

## Estructura del repositorio

```text
CNN_Clasificacion_Defectos_Pintura/
│
├── 1_7K mejorado.ipynb
├── README.md
├── .gitignore
│
└── resultados_cnn/
    ├── 01_CNN_Original/
    │   ├── historial.csv
    │   ├── accuracy.png
    │   ├── loss.png
    │   └── matriz_confusion.png
    │
    ├── 02_CNN_L1/
    ├── 03_CNN_Best_Learning_Rate/
    ├── 04_CNN_Functional_API/
    │
    ├── comparacion_modelos.csv
    ├── comparacion_metricas_por_clase.csv
    └── configuracion_learning_rate.json
```

## Autor

Proyecto académico y de experimentación en Deep Learning.

**Herramientas principales:** Python, TensorFlow y Keras.
