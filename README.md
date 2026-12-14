# Clasificación de defectos superficiales en recubrimientos industriales mediante CNN

## Descripción del proyecto

Este proyecto explora la aplicación de redes neuronales convolucionales (CNN) para la clasificación automática de defectos superficiales presentes en recubrimientos industriales, utilizando imágenes RGB.

El trabajo comprende la adquisición y exploración de un conjunto de datos de defectos de pintura mediante **Roboflow**, el procesamiento de anotaciones en formato COCO, la extracción de regiones de interés (*Region of Interest*, ROI), la preparación de imágenes para clasificación y el entrenamiento de diferentes arquitecturas de CNN mediante TensorFlow y Keras.

Se estudian distintas configuraciones de arquitectura, regularización y optimización para analizar su influencia en el desempeño de clasificación y en la identificación de diferentes tipos de defectos.

El proyecto constituye una etapa de experimentación en visión artificial y Deep Learning, orientada a comprender las posibilidades y limitaciones de la inspección visual automatizada de superficies pintadas.

## Objetivos

- Explorar y preparar un conjunto de imágenes de defectos en recubrimientos industriales.
- Procesar anotaciones de detección de objetos para extraer regiones correspondientes a defectos superficiales.
- Construir un conjunto de datos de clasificación a partir de las regiones de interés extraídas.
- Implementar y comparar diferentes configuraciones de redes neuronales convolucionales.
- Analizar el comportamiento de los modelos mediante métricas globales y métricas por categoría.
- Identificar las principales dificultades de clasificación y oportunidades de mejora.

## Dataset

### Fuente de datos

Las imágenes se obtuvieron mediante la API de **Roboflow**, utilizando el proyecto `1.7`, perteneciente al workspace `juan-pablo-diaz-gonzalez`.

La versión utilizada corresponde a la versión 1 del proyecto, descargada en formato COCO (*Common Objects in Context*).

| Característica | Descripción |
|---|---|
| Plataforma | Roboflow |
| Proyecto | 1.7 |
| Versión | 1 |
| Tipo de anotación | Object Detection |
| Formato de exportación | COCO |
| Imágenes originales | 1.675 |
| Clases con anotaciones | 7 |

### Distribución del conjunto de datos

El conjunto original está organizado en tres particiones:

| Partición | Número de imágenes |
|---|---:|
| Train | 1.424 |
| Validation | 168 |
| Test | 83 |
| **Total** | **1.675** |

### Categorías originales

El proyecto de Roboflow contiene las siguientes categorías:

| Clase | Descripción |
|---|---|
| `BLISTERING` | Ampollamiento o formación de ampollas en el recubrimiento. |
| `BUBBLES` | Formación de burbujas superficiales. |
| `FISHEYE` | Defectos con apariencia de ojo de pez. |
| `ORANGEPEEL` | Textura superficial irregular similar a la cáscara de naranja. |
| `SAG` | Descolgamiento o escurrimiento de pintura. |
| `SCRATCH` | Rayaduras o arañazos en la superficie. |
| `SOLVENTPOP` | Poros o pequeñas cavidades asociados a la liberación de solventes. |

## Preparación y procesamiento de imágenes

El dataset original utiliza anotaciones de detección de objetos en formato COCO. Estas anotaciones proporcionan información sobre la ubicación de los defectos mediante cajas delimitadoras (*bounding boxes*).

A partir de esta información se desarrolló un procedimiento para transformar el conjunto de detección en uno de clasificación de imágenes.

El procesamiento comprende:

1. Conexión al workspace y al proyecto mediante la API de Roboflow.
2. Descarga de la versión 1 del dataset en formato COCO.
3. Exploración de imágenes, anotaciones y categorías.
4. Visualización de las cajas delimitadoras sobre las imágenes originales.
5. Selección de cuatro categorías para los experimentos de clasificación.
6. Extracción de regiones de interés utilizando las coordenadas de las anotaciones.
7. Redimensionamiento de los recortes a 224 × 224 píxeles.
8. Aplicación de técnicas de aumento de datos para equilibrar las categorías del conjunto de entrenamiento.

### Categorías seleccionadas

Para los experimentos de clasificación se seleccionaron cuatro categorías:

- `SCRATCH`
- `SOLVENTPOP`
- `SAG`
- `ORANGEPEEL`

Las categorías `BLISTERING`, `BUBBLES` y `FISHEYE` no se incluyeron en esta etapa de experimentación.

### Extracción de regiones de interés

Se utilizaron las coordenadas de las cajas delimitadoras del formato COCO para extraer los recortes correspondientes a cada defecto.

Cada región extraída se convirtió a RGB y se redimensionó a 224 × 224 píxeles.

Este procedimiento permite construir un conjunto de imágenes centradas en los defectos, facilitando el entrenamiento de modelos de clasificación.

### Balanceo del conjunto de entrenamiento

Se estableció un objetivo de 780 imágenes por categoría mediante la extracción de recortes originales y la aplicación de aumentación de datos cuando fue necesario.

| Categoría | Recortes originales | Imágenes aumentadas | Total |
|---|---:|---:|---:|
| `SCRATCH` | 780 | 0 | 780 |
| `SOLVENTPOP` | 664 | 116 | 780 |
| `SAG` | 438 | 342 | 780 |
| `ORANGEPEEL` | 397 | 383 | 780 |
| **Total** | **2.279** | **841** | **3.120** |

*Nota: la tabla anterior corresponde a los conteos registrados durante el procesamiento. La carga efectiva del directorio de entrenamiento reportó 3.004 archivos: 780 para SCRATCH, 664 para SOLVENTPOP, 780 para SAG y 780 para ORANGEPEEL. La diferencia corresponde a que los conteos de aumentación y los archivos generados deben verificarse conjuntamente antes de considerar definitivo el balanceo.*

Las técnicas de aumentación implementadas incluyen:

- Volteo horizontal (*RandomFlip*).
- Rotación aleatoria (*RandomRotation*).
- Zoom aleatorio (*RandomZoom*).
- Variación de brillo (*RandomBrightness*).
- Variación de contraste (*RandomContrast*).

La aumentación se aplicó durante la preparación del conjunto de entrenamiento.

### Conjunto de validación

Las regiones de interés también se extrajeron de las anotaciones de validación, manteniendo las imágenes originales de esta partición sin aumentación artificial.

El conjunto resultante contiene 233 recortes distribuidos de la siguiente manera:

| Categoría | Recortes de validación |
|---|---:|
| `ORANGEPEEL` | 80 |
| `SAG` | 18 |
| `SCRATCH` | 119 |
| `SOLVENTPOP` | 16 |
| **Total** | **233** |

Es importante señalar que el conjunto de validación conserva un desbalance considerable entre categorías.

## Arquitecturas y experimentos

Se implementaron cuatro experimentos basados en redes neuronales convolucionales.

### 1. CNN original (Baseline)

Se implementó una arquitectura secuencial mediante Keras, compuesta por:

- Tres bloques convolucionales con 32, 64 y 128 filtros.
- Capas MaxPooling2D.
- Capa Flatten.
- Capa Dense de 128 neuronas.
- Regularización Dropout de 0.5.
- Capa de salida Softmax para cuatro categorías.

### 2. CNN con regularización L1

Se incorporó regularización L1 para estudiar su influencia en la complejidad del modelo, el sobreajuste y la capacidad de generalización.

### 3. Búsqueda de Learning Rate

Se utilizó Keras Tuner mediante una búsqueda aleatoria (*Random Search*) para explorar diferentes valores de tasa de aprendizaje.

La búsqueda empleó `val_accuracy` como métrica objetivo.

Se configuraron cuatro pruebas (*trials*) y un máximo de cinco épocas para la búsqueda, complementadas con EarlyStopping.

### 4. CNN con Functional API

Se implementó una arquitectura equivalente a la CNN original utilizando la API funcional de Keras.

Este experimento permite comparar dos formas de construcción de modelos manteniendo una arquitectura convolucional comparable.

## Preprocesamiento y entrenamiento

Los parámetros principales utilizados fueron:

| Parámetro | Configuración |
|---|---|
| Tamaño de entrada | 224 × 224 píxeles |
| Canales | 3 (RGB) |
| Batch size | 32 |
| Seed | 42 |
| Normalización | `Rescaling(1./255)` |
| Optimizador | Adam |
| Función de pérdida | `sparse_categorical_crossentropy` |
| Activación de salida | Softmax |
| Número de categorías | 4 |

Los modelos se entrenaron utilizando los conjuntos de entrenamiento y validación preparados previamente.

## Evaluación

Se utilizaron diferentes métricas para analizar el comportamiento de los modelos:

- Accuracy de entrenamiento.
- Accuracy de validación.
- Loss de entrenamiento.
- Loss de validación.
- Precision.
- Recall.
- F1-score.
- Matrices de confusión.
- Falsos positivos (FP).
- Falsos negativos (FN).

También se generaron gráficas de Accuracy y Loss para estudiar la evolución del entrenamiento e identificar posibles comportamientos de sobreajuste.

## Resultados experimentales

### Comparación global de modelos

Los cuatro experimentos fueron evaluados sobre el conjunto de validación de 233 recortes.

| Modelo | Épocas | Accuracy entrenamiento | Accuracy validación final | Mejor accuracy validación |
|---|---:|---:|---:|---:|
| CNN Original | 20 | 91.84 % | 84.12 % | 87.12 % |
| CNN L1 | 20 | 87.28 % | 84.98 % | 84.98 % |
| Best Learning Rate | 5 | 68.71 % | 80.26 % | 84.55 % |
| Functional API | 20 | 92.74 % | 85.41 % | 85.41 % |

La CNN Original alcanzó su mejor accuracy de validación durante la época 11, con un 87.12 %.

Por su parte, la arquitectura Functional API obtuvo el mayor accuracy al finalizar el entrenamiento, con un 85.41 %.

El experimento Best Learning Rate alcanzó un máximo de 84.55 % durante la tercera época. Mediante EarlyStopping se restauraron los pesos correspondientes a la mejor época.

### Análisis general

Los resultados muestran que las cuatro configuraciones lograron aprender características visuales relevantes para diferenciar los defectos seleccionados.

Sin embargo, el accuracy global no es suficiente para determinar la capacidad de identificación de cada categoría, especialmente considerando el desbalance presente en el conjunto de validación.

Por esta razón, se requiere complementar la comparación global con una evaluación por clase, verificando previamente la correspondencia entre los índices numéricos de TensorFlow y los nombres de las categorías.

## Conclusiones

1. La combinación de Roboflow, anotaciones COCO y procesamiento de regiones de interés permitió transformar un conjunto de detección de defectos en uno de clasificación de imágenes.

2. La extracción de regiones de interés permitió centrar los experimentos en las características visuales de cada defecto, en lugar de utilizar exclusivamente las imágenes completas.

3. Los cuatro experimentos alcanzaron accuracies de validación superiores al 80 %, mostrando que las CNN pueden aprender patrones visuales relevantes para la clasificación de defectos superficiales.

4. Las diferencias entre accuracy de entrenamiento y validación, así como el comportamiento de la función de pérdida, evidencian la importancia de estudiar la generalización y el sobreajuste.

5. El desbalance del conjunto de validación representa una limitación importante para interpretar el desempeño global de los modelos.

6. La comparación entre arquitecturas debe complementarse con métricas por categoría y análisis de errores para determinar qué defectos presentan mayores dificultades de identificación.

## Trabajo futuro

- Corregir y verificar la correspondencia entre índices de clase y nombres en la evaluación.
- Recalcular las matrices de confusión y las métricas por categoría.
- Evaluar los modelos sobre el conjunto de prueba independiente.
- Explorar regularización L2 y combinaciones L1 + L2.
- Investigar estrategias adicionales de balanceo de clases.
- Evaluar arquitecturas preentrenadas mediante Transfer Learning.
- Analizar las regiones de interés que presentan mayores dificultades de clasificación.
- Explorar la incorporación de información UV y multiespectral para estudiar defectos que no son suficientemente distinguibles mediante imágenes RGB.

## Estructura del repositorio

```text
CNN_Clasificacion_Defectos_Pintura/
│
├── 1_7K mejorado.ipynb
├── README.md
├── .gitignore
│
├── learning_rate_search/
│   └── cnn_lr_search_4_trials/
│
└── resultados_cnn/
    ├── 01_CNN_Original/
    ├── 02_CNN_L1/
    ├── 03_CNN_Best_Learning_Rate/
    ├── 04_CNN_Functional_API/
    │
    ├── comparacion_modelos.csv
    ├── comparacion_metricas_por_clase.csv
    └── configuracion_learning_rate.json
```

## Tecnologías utilizadas

- Python
- TensorFlow
- Keras
- Keras Tuner
- Roboflow
- NumPy
- Pandas
- Matplotlib
- Pillow
- Scikit-learn
- Jupyter Notebook
- Visual Studio Code

## Autor

Proyecto académico y de experimentación en visión artificial y Deep Learning.

**Herramientas principales:** Python, TensorFlow, Keras y Roboflow.
