# Clasificación y segmentación generativa de fracturas

Aplicación interactiva de investigación en imágenes biomédicas, correspondiente a la fase 6 de CRISP-DM. Combina el clasificador **MobileNetV2** y el segmentador **CVAE V2** entrenados en el proyecto académico. FracAtlas es el conjunto de datos empleado, no el nombre ni el autor de esta aplicación.

> **Alcance:** prototipo académico experimental. No es un dispositivo médico ni constituye diagnóstico. Utiliza imágenes públicas o anonimizadas; no cargues radiografías con datos identificables ni utilices sus salidas para tomar decisiones clínicas.

## Inicio rápido (Windows)

1. Instala [Python 3.12](https://www.python.org/downloads/) y [Git para Windows](https://git-scm.com/download/win).
2. Extrae el archivo ZIP. En la carpeta que contiene `app.py`, haz clic derecho y abre Git Bash.
3. Comprueba la integridad de los dos checkpoints, crea un entorno virtual, instala las dependencias y ejecuta la aplicación:

```bash
py -3.12 verificar.py
py -3.12 -m venv .venv
source .venv/Scripts/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Abre la URL local que muestra la terminal, normalmente http://localhost:8501. Para detener la aplicación pulsa Ctrl+C. Las dependencias son de CPU: no necesitas GPU, Colab ni montar Google Drive. En Linux/macOS, usa `python3.12` y `source .venv/bin/activate` en lugar de los dos comandos de Windows; el entorno probado fue Linux.

## Uso

- **Inicio:** explicación y ejemplo de una salida histórica.
- **Analizar radiografía:** selecciona un ejemplo o carga PNG/JPEG (8 bits, máximo 15 MiB y 16 megapíxeles). Ejecuta el pipeline con los pesos originales. Compara radiografía, máscara, superposición, contorno y mapa continuo. Puedes adjuntar una máscara binaria de referencia alineada.
- **Evaluación experimental:** métricas de la ejecución histórica, comparación de umbrales, Dice/IoU, errores por etapas, incertidumbre y análisis por región y área.
- **Casos demostrativos:** cuatro casos representativos del conjunto de prueba, con predicciones históricas identificadas como tales y la opción de ejecutarlos nuevamente.
- **Metodología y modelos:** procesamiento, arquitectura, fases CRISP-DM, identificación de checkpoints y fuentes.

### Revisión manual independiente

1. Ejecuta una radiografía. Abre **Revisión manual** y crea una copia de trabajo; para una clasificación negativa puedes iniciar una anotación vacía. Esto no cambia la clasificación.
2. Selecciona **Polígono · añadir**, marca vértices con el ratón, ajusta su posición arrastrándolos y pulsa **Cerrar polígono**. Para eliminar una zona, usa **Polígono · retirar**. También hay pincel, borrador, selección rectangular con recorte de máscara, zoom, opacidad, deshacer/rehacer y regla en píxeles.
3. Pulsa **Aplicar edición manual** para enviar los cambios al servidor. Confirma antes de abandonar la pestaña o aplicar otra operación.
4. Opcionalmente, usa los ajustes morfológicos (ampliar, reducir, suavizar o retirar regiones pequeñas), o reconstruye la copia a partir de un umbral alternativo del mapa continuo.
5. Inspecciona la comparación automática/manual. Las medidas se expresan en píxeles sobre la cuadrícula original orientada, no en dimensiones físicas. Con una referencia válida se calculan Dice, IoU y errores por píxel.
6. Desde **Descargas**, guarda los PNG o el ZIP que separa los resultados automáticos de la revisión manual e incluye un registro JSON de trazabilidad. Las ediciones no reentrenan los modelos ni cambian la evaluación histórica.

El editor del notebook de Colab se ha adaptado con un componente Canvas propio de Streamlit v2. No se necesitan Gradio, ngrok ni un servicio externo de anotación. No se incluye crecimiento guiado, calibración física, segmentación forzada ni análisis por lotes en esta versión.

## Procedimiento reproducido

- Entrada: imagen orientada, escala de grises, adaptación proporcional a 454 × 454 y relleno. Para el clasificador se replican tres canales y no se aplica normalización externa porque la arquitectura guardada incorpora la transformación.
- MobileNetV2: el filtro compara la puntuación con 0,41. Solo las puntuaciones iguales o superiores activan el CVAE.
- CVAE: entrada de un canal normalizada a [0,1], inferencia determinista con la media del prior condicionado, mapa continuo y máscara binaria con umbral por píxel de 0,50.
- Se conserva la geometría para visualizar y exportar máscaras en la cuadrícula original. Las métricas espaciales frente a una referencia se calculan sobre la cuadrícula preparada.
- La revisión humana se mantiene separada; no es parte del pipeline evaluado.

## Organización

```text
app.py                      # Interfaz Streamlit
inferencia.py               # Carga e inferencia en CPU
modelos.py                  # Arquitectura original CVAE
preprocesamiento.py         # Preparación y geometría espacial
visualizacion.py            # Máscaras, métricas, exportación
verificar.py                # Huellas y estructura de los checkpoints
configuracion.json          # Umbrales, rutas y SHA-256
editor_component.py         # Integración del editor con Streamlit
editor/                     # HTML, JavaScript y CSS del lienzo
assets/                     # Estilo, diagrama y figuras
datos/evaluacion.json       # Resumen de resultados históricos
ejemplos/                   # Cuatro ejemplos públicos preparados
weights/                    # Modelos originales
tests/                      # Pruebas reproducibles
.streamlit/config.toml      # Configuración visual y tamaño de carga
requirements.txt            # Dependencias
GUIA_DESPLIEGUE.md          # GitHub y Streamlit paso a paso
PRUEBAS.md                  # Evidencia y alcance de las verificaciones
```

## Pruebas

```bash
python verificar.py
python tests/test_utilidades.py
python tests/prueba_inferencia.py
python tests/prueba_interfaz.py
```

Ver [PRUEBAS.md](PRUEBAS.md). Las cuatro imágenes históricas son pruebas de regresión, no una nueva muestra externa. Las métricas de evaluación provienen de la ejecución integrada del 29/11/2026, no se recalculan al cargar la aplicación.

## Datos y atribución

- I. Abedeen et al., “FracAtlas: A Dataset for Fracture Classification, Localization and Segmentation of Musculoskeletal Radiographs,” *Scientific Data*, vol. 10, art. 521, 2023. https://doi.org/10.1038/s41597-023-02432-4
- FracAtlas v7, Figshare, https://doi.org/10.6084/m9.figshare.22363012.v7. Licencia [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Los ejemplos se adaptaron a 454 × 454; las máscaras de referencia proceden de las anotaciones y la preparación del proyecto, y en el caso sin fractura se emplea una máscara vacía derivada de la etiqueta. Las salidas históricas fueron generadas por los modelos académicos.
- M. Sandler et al., “MobileNetV2: Inverted Residuals and Linear Bottlenecks,” CVPR, 2018. https://doi.org/10.1109/CVPR.2018.00474
- K. Sohn, X. Yan y H. Lee, “Learning Structured Output Representation Using Deep Conditional Generative Models,” NeurIPS, 2015. https://proceedings.neurips.cc/paper/2015/hash/8d55a249e6baa5c06772297520da2051-Abstract.html

Proyecto académico independiente, Universidad del Cauca. No implica afiliación ni respaldo de los autores de FracAtlas. Antes de publicar, confirma la autorización para distribuir tus pesos y el código del proyecto; no añadas información clínica identificable, credenciales ni carpetas privadas.
