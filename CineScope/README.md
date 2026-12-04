# CineScope: El ojo del director

**Reconocimiento de planos cinematográficos mediante redes neuronales convolucionales (CNN).**

CineScope es una aplicación desarrollada en Python que analiza fotogramas de películas y los clasifica en tres categorías: **primer plano, plano medio y plano general**. Incluye dos modelos de clasificación y una interfaz interactiva que permite analizar imágenes propias o del conjunto de prueba y comparar sus resultados.

## Objetivo

Explorar cómo una CNN aprende patrones visuales relacionados con la composición cinematográfica y evaluar las diferencias entre una red entrenada desde cero y otra basada en aprendizaje por transferencia (*transfer learning*).

## Funcionalidades

- Clasificación de imágenes en **primer plano**, **plano medio** y **plano general**.
- Carga de fotografías JPG y PNG desde la interfaz.
- Selección de fotogramas del conjunto de prueba, cuando está disponible localmente.
- Visualización de las probabilidades estimadas para cada categoría.
- Selección entre **CineScope V1**, **CineScope V2** y un modo para **comparar ambos modelos** sobre la misma imagen.
- Procesamiento de imágenes con **OpenCV**, incluyendo conversión de color y una demostración de detección de bordes mediante Canny.
- Interfaz con estética cinematográfica creada en **Streamlit**.

## Tecnologías utilizadas

| Tecnología | Uso en el proyecto |
| --- | --- |
| **Python** | Lenguaje principal de programación. |
| **TensorFlow / Keras** | Construcción, entrenamiento, evaluación y ejecución de las CNN. |
| **MobileNetV2** | Arquitectura CNN preentrenada utilizada en la segunda versión. |
| **OpenCV** | Lectura y conversión de imágenes; visualización adicional de bordes. |
| **Pillow** | Preparación y manejo de imágenes. |
| **NumPy** | Manipulación de matrices numéricas. |
| **Hugging Face Datasets** | Acceso al conjunto de fotogramas etiquetados. |
| **Streamlit** | Interfaz web interactiva. |

## Dataset

Se utilizó el conjunto de datos público [*Types of Film Shots*](https://huggingface.co/datasets/szymonrucinski/types-of-film-shots), alojado en Hugging Face. Se seleccionaron tres categorías y se equilibró el conjunto con **116 imágenes por clase**, para un total de **348 fotografías**.

La distribución utilizada fue aproximadamente **70% para entrenamiento, 15% para validación y 15% para prueba**:

| Conjunto | Imágenes | Propósito |
| --- | ---: | --- |
| Entrenamiento | 243 | Ajustar los parámetros del modelo. |
| Validación | 51 | Revisar el aprendizaje y seleccionar el modelo. |
| Prueba | 54 | Medir el rendimiento con imágenes reservadas. |
| **Total** | **348** | |

En la primera versión se trabajó con imágenes de **128 × 128 píxeles**. Posteriormente se recuperaron fotografías con mayor resolución para preparar la segunda versión, con entradas de **224 × 224 píxeles** y conservación de la proporción original.

> Las etiquetas de planos cinematográficos pueden ser ambiguas y el conjunto de prueba es pequeño. Los resultados obtenidos no garantizan el mismo desempeño en cualquier película o imagen nueva.

## Modelos y resultados

### CineScope V1 — CNN desde cero

Se construyó una red con capas convolucionales (`Conv2D`), agrupamiento (`MaxPooling2D`), una capa `Flatten` y capas densas (`Dense`). Se entrenó desde pesos iniciales con las imágenes preparadas a 128 × 128 píxeles.

**Exactitud en prueba: 40.74% (22 de 54 imágenes).**

### CineScope V2 — MobileNetV2

La segunda versión utiliza **MobileNetV2 con pesos preentrenados en ImageNet** como extractor de características visuales. Sus pesos base se congelaron y se entrenó un clasificador nuevo para los tres tipos de plano. Se utilizaron fotografías originales preparadas a 224 × 224 píxeles.

**Exactitud en validación: 86.27% (44 de 51 imágenes).**  
**Exactitud en prueba: 87.04% (47 de 54 imágenes).**

| Métrica | V1 | V2 |
| --- | ---: | ---: |
| Exactitud en prueba | 40.74% | **87.04%** |
| Tamaño de entrada | 128 × 128 | 224 × 224 |
| Estrategia | Entrenamiento desde cero | Aprendizaje por transferencia |

La mejora observada fue de **46.30 puntos porcentuales** en el conjunto de prueba. Como se modificaron tanto la arquitectura como la resolución de las imágenes, no es posible atribuir la mejora a un único cambio.

## Estructura del proyecto

```text
CineScope/
├── .streamlit/
│   └── config.toml             # Configuración visual de Streamlit
├── datos/
│   ├── modelo_v1/             # Dataset preparado para V1
│   └── modelo_v2/             # Fotografías de mayor resolución para V2
├── modelos/
│   ├── cinescope_cnn.keras    # CNN V1 entrenada
│   └── cinescope_v2_224.keras # CNN V2 entrenada
├── app_cinescope.py           # Aplicación final: Streamlit + OpenCV + modelos
├── cinescope_style.css        # Estilos de la interfaz
├── explorar_dataset.py       # Exploración inicial de categorías
├── preparar_dataset.py       # Preparación y división del primer dataset
├── recuperar_dataset_completo.py # Recuperación de fotografías originales
├── revisar_imagenes_v2.py    # Revisión visual mediante mosaicos
├── entrenar_cnn.py           # Entrenamiento V1
├── entrenar_cnn_v2.py        # Entrenamiento V2
└── README.md
```

También pueden existir archivos auxiliares o copias de respaldo que no son necesarios para ejecutar la aplicación principal.

## Instalación y ejecución

### 1. Obtener el proyecto

Clona el repositorio desde GitHub o descarga su contenido como ZIP y abre la carpeta `CineScope` en Visual Studio Code.

### 2. Crear y activar un entorno virtual

Desde la terminal, dentro de la carpeta del proyecto:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

En Windows, la activación habitual es `.venv\Scripts\activate`.

Usa una versión de Python compatible con la versión de TensorFlow que vayas a instalar.

### 3. Instalar las bibliotecas

```bash
python -m pip install --upgrade pip
python -m pip install tensorflow streamlit opencv-python pillow numpy datasets
```

**Nota:** si vas a reproducir exactamente el entorno de entrenamiento, conviene registrar las versiones utilizadas en un archivo `requirements.txt`. La disponibilidad de TensorFlow depende de la versión de Python y del sistema operativo.

### 4. Comprobar los archivos necesarios

La aplicación utiliza estos archivos locales:

```text
modelos/cinescope_cnn.keras
modelos/cinescope_v2_224.keras
datos/modelo_v2/entrenamiento/
datos/modelo_v2/prueba/
```

Para comparar correctamente fotografías del conjunto de prueba con la V1, también utiliza `datos/modelo_v1/prueba/`. Si los datasets o los modelos no están incluidos en el repositorio, **deben recuperarse o generarse localmente antes de ejecutar la aplicación**. Los scripts de preparación y entrenamiento muestran el proceso seguido en el proyecto.

### 5. Iniciar CineScope

```bash
python -m streamlit run app_cinescope.py
```

La aplicación se abrirá normalmente en `http://localhost:8501`.

## Uso de la aplicación

1. Selecciona **V1**, **V2** o **Comparar**.
2. Elige un fotograma del conjunto de prueba o sube una imagen JPG/PNG.
3. Consulta la categoría predicha y las probabilidades estimadas.
4. Abre la opción de **procesamiento con OpenCV** para visualizar los bordes detectados mediante Canny.

La detección de bordes es una visualización adicional: **la CNN realiza la clasificación a partir de la fotografía a color**, no del mapa de bordes.

## Consideraciones y limitaciones

- CineScope identifica únicamente los **tres tipos de plano** para los que fue entrenado; no reconoce automáticamente películas, directores ni personajes.
- Los valores de salida son **predicciones del modelo**, no certezas.
- La evaluación se realizó con un conjunto de prueba de 54 imágenes y debe interpretarse dentro de ese alcance.
- El contenido cinematográfico utilizado como dataset pertenece a sus respectivos titulares. Revisa sus condiciones de uso antes de redistribuir imágenes en un repositorio público.
- Evita publicar el entorno virtual `.venv/`, archivos temporales o colecciones completas de imágenes sin necesidad. Si compartes pesos `.keras`, verifica las restricciones de tamaño de GitHub y considera Git LFS para archivos grandes.

## Origen del dataset

- [Types of Film Shots — Hugging Face](https://huggingface.co/datasets/szymonrucinski/types-of-film-shots)

---

**CineScope** es un proyecto académico de aprendizaje automático enfocado en explorar el reconocimiento de imágenes, la evaluación de modelos CNN y el aprendizaje por transferencia.
