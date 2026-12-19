# Evidencia de pruebas locales

Fecha: 18 de diciembre de 2026. Entorno Linux CPU, Python 3.12.16, Streamlit 1.68.0, TensorFlow CPU 2.21.0, Keras 3.13.2, PyTorch 2.14.1+cpu. `pip check`: sin dependencias rotas.

## Regresión del pipeline con pesos originales

Con `python tests/prueba_inferencia.py` se verificaron las huellas de ambos checkpoints, las cuatro decisiones del procedimiento y la salida espacial de los tres casos que activan CVAE:

| Caso | Puntuación histórica | Puntuación obtenida | CVAE | IoU frente a máscara histórica |
| --- | ---: | ---: | --- | ---: |
| img0001148 | 0.957113802 | 0.957113564 | Sí | 1.000 |
| img0002619 | 0.999939561 | 0.999939561 | Sí | 1.000 |
| img0000284 | 0.140407696 | 0.140407726 | No | No aplica |
| img0000043 | 0.475891531 | 0.475892514 | Sí | 1.000 |

Tolerancia de puntuación: 0,0001; tolerancia de IoU: >= 0,99. Máximo error observado: aproximadamente 9,83 × 10^-7. Las tres máscaras binarias coincidieron completamente con las históricas. El caso clasificado como negativo (fractura omitida) no ejecutó el segmentador. Esto demuestra reproducción en esos casos, **no** eficacia clínica ni evaluación externa. El IoU de regresión compara dos salidas del mismo procedimiento, no con la anotación de fractura.

## Funciones y estado de la aplicación

- 6 pruebas unitarias superadas: transformación geométrica, referencia binaria, métricas, edición y exportación independiente, operaciones morfológicas, rechazo de archivos no válidos.
- `streamlit.testing.v1.AppTest`: las cinco secciones se ejecutaron sin excepciones. Se probó selección de ejemplo, inferencia positiva, comparación, creación de copia manual, vaciado, deshacer, morfología, descarga (generación del contenido), cambio de imagen y rama negativa. Se comprobó que las operaciones de revisión conservan la máscara automática.
- JavaScript del lienzo: verificación de sintaxis con Node.js aprobada. El envío y recepción de edición se programaron mediante la API oficial de componentes v2. No pudo completarse una prueba con navegador gráfico porque el ejecutable Chromium del entorno local no estaba disponible. Es necesario verificar los clics reales del ratón, el lienzo y la apariencia visual al ejecutar la aplicación (véase GUIA_DESPLIEGUE.md).
- Streamlit arrancó localmente. No se ha verificado la ejecución en el equipo Windows del usuario ni el alojamiento Community Cloud.

## Límite de las evidencias

Los casos y resultados históricos pertenecen al conjunto de prueba utilizado durante desarrollo; no constituyen validación prospectiva ni evaluación externa. Los resultados editados son anotaciones del usuario y no son resultados de aprendizaje automático. La aplicación utiliza los datos preparados y no realiza entrenamiento.

Las referencias binarias de los tres casos etiquetados con fractura también se contrastaron con las máscaras históricas. Los respectivos Dice integrados reproducen los resultados originales (0,8879598662; 0; 0). Para la falsa alarma, se comprobó que la referencia derivada está vacía.
