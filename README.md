# Clasificación de defectos en recubrimientos industriales mediante CNN

## Descripción del proyecto

Este proyecto explora el uso de redes neuronales convolucionales (CNN) para la clasificación automática de defectos superficiales en recubrimientos industriales mediante imágenes RGB.

Se implementan y comparan diferentes configuraciones de una CNN con el propósito de comprender cómo influyen algunas decisiones de diseño y entrenamiento en el desempeño del modelo.

El proyecto hace parte de un proceso de aprendizaje y experimentación en Deep Learning, con una posible aplicación en sistemas de inspección visual de recubrimientos industriales.

## Objetivo

Desarrollar y evaluar modelos de redes neuronales convolucionales capaces de clasificar diferentes tipos de defectos presentes en superficies pintadas.

Además, estudiar el efecto de distintas estrategias de entrenamiento y regularización sobre el rendimiento y la capacidad de generalización de los modelos.

## Clases de clasificación

El modelo trabaja con cuatro categorías de defectos:

| Clase | Descripción |
|---|---|
| `SCRATCH` | Rayaduras o arañazos en la superficie |
| `SOLVENTPOP` | Defectos asociados a la aparición de pequeñas ampollas o poros por solvente |
| `SAG` | Descolgamiento o escurrimiento de pintura |
| `ORANGEPEEL` | Textura superficial irregular similar a la cáscara de naranja |

## Tecnologías utilizadas

- Python
- TensorFlow
- Keras
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Jupyter Notebook
- Visual Studio Code

## Arquitectura y experimentos

Se implementan cuatro experimentos para estudiar diferentes aspectos del entrenamiento de redes neuronales convolucionales.

### 1. CNN original (Baseline)

Arquitectura secuencial compuesta por capas convolucionales, capas de agrupamiento (MaxPooling), una capa densa y una capa de salida Softmax para la clasificación multiclase.

### 2. CNN con regularización L1

Se incorpora regularización L1 en los pesos de las capas para estudiar su efecto sobre la complejidad del modelo y el sobreajuste (*overfitting*).

### 3. Búsqueda de Learning Rate

Se utiliza Keras Tuner para explorar diferentes valores de tasa de aprendizaje y seleccionar una configuración según el desempeño de validación.

### 4. CNN con Functional API

Se implementa una arquitectura equivalente a la CNN original utilizando la API funcional de Keras, con el propósito de explorar otra forma de construir modelos y representar sus conexiones.

## Preprocesamiento

- Redimensionamiento de imágenes a 224 × 224 píxeles.
- Normalización de valores de píxeles mediante una capa `Rescaling(1./255)`.
- Organización de los datos en conjuntos de entrenamiento y validación.
- Clasificación multiclase mediante etiquetas enteras y función de pérdida `sparse_categorical_crossentropy`.

## Evaluación

Los modelos se evalúan utilizando:

- Accuracy de entrenamiento.
- Accuracy de validación.
- Loss de entrenamiento.
- Loss de validación.
- Comportamiento durante las épocas de entrenamiento.
- Comparación entre los experimentos.

Se generan gráficas de Accuracy y Loss para analizar el aprendizaje y detectar posibles comportamientos de sobreajuste.

## Estructura del repositorio

```text
CNN_Clasificacion_Defectos_Pintura/
│
├── EstudIA_C2_FashionMNIST_MLOps.ipynb
├── README.md
├── .gitignore
│
└── resultados_cnn/
    ├── 01_CNN_Original/
    ├── 02_CNN_L1/
    ├── 03_CNN_Best_Learning_Rate/
    └── 04_CNN_Functional_API/
```

## Resultados

Los resultados cuantitativos y las gráficas comparativas se incorporarán una vez finalizados los cuatro experimentos.

Se analizará el comportamiento de cada configuración para identificar sus ventajas, limitaciones y diferencias en términos de generalización.

## Trabajo futuro

- Explorar regularización L2 y combinaciones L1 + L2.
- Evaluar técnicas de aumento de datos (*Data Augmentation*).
- Analizar métricas adicionales como Precision, Recall y F1-score.
- Construir matrices de confusión.
- Explorar arquitecturas preentrenadas mediante Transfer Learning.
- Investigar estrategias para mejorar la generalización del modelo.

## Autor

Proyecto académico y de experimentación en Deep Learning.

**Herramientas principales:** Python, TensorFlow y Keras.
