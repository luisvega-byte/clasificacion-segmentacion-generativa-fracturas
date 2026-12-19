# Guía de despliegue · fase 6

## 1. Preparación

Extrae el ZIP. Debes localizar una carpeta que contenga `app.py`, `requirements.txt`, `weights/`, `editor/` y `.streamlit/`. No subas el ZIP como un solo archivo al repositorio. No necesitas descargar nuevamente los modelos desde Drive: los dos checkpoints originales ya están incluidos. Comprueba sus huellas ejecutando `py -3.12 verificar.py` (o `python verificar.py`).

Es opcional pero aconsejable probar primero en tu equipo siguiendo README.md. Si el equipo tiene solo CPU, es suficiente. Usa Python 3.12 para reproducir el entorno de pruebas.

## 2. Crear el repositorio

Visita https://github.com/new, entra en tu cuenta y crea un repositorio:

- Nombre recomendado: `clasificacion-segmentacion-generativa-fracturas`.
- Descripción: Aplicación académica de clasificación y segmentación generativa de fracturas en radiografías.
- Visibilidad: pública **si tienes autorización para distribuir código, pesos y ejemplos** y quieres que el profesor pueda acceder. Si necesitas conservarlo privado, comprueba que Streamlit y el profesor tengan acceso.
- No inicialices con README, licencia ni .gitignore: estos archivos se gestionan localmente y no hacen falta para inicializar el remoto. Si utilizas una licencia propia, agrégala después de verificar derechos.

Copia la URL HTTPS del repositorio que crea GitHub.

## 3. Subir los archivos con Git Bash

Instala Git para Windows desde https://git-scm.com/download/win si no lo tienes. Abre Git Bash en la carpeta extraída que contiene app.py (en Windows, clic derecho sobre la carpeta, **Open Git Bash here**). Comprueba la ubicación con `ls -a`.

```bash
git init -b main
git add .
git status
git commit -m "Despliegue experimental CRISP-DM fase 6"
git remote add origin https://github.com/TU_USUARIO/clasificacion-segmentacion-generativa-fracturas.git
git push -u origin main
```

Reemplaza TU_USUARIO por tu usuario real. Si Git pide identidad, usa tu nombre y correo (o el correo noreply que te muestra GitHub) con `git config user.name "Tu nombre"` y `git config user.email "tu-correo"`, y repite el commit. Si pide autenticación, utiliza el flujo oficial de Git Credential Manager; no compartas tokens ni contraseñas.

Revisa que GitHub muestre los archivos y las carpetas completas, en particular:

- `weights/mejor_mobilenetv2_referencia.keras` (25.985.520 bytes).
- `weights/mejor_cvae.pt` (9.658.895 bytes).

Ambos pesos quedan por debajo de 100 MiB, de modo que no se necesita Git LFS ni compresión adicional. GitHub documenta los límites en https://docs.github.com/en/repositories/working-with-files/managing-files/adding-a-file-to-a-repository.

## 4. Desplegar en Streamlit Community Cloud

1. Ingresa a https://share.streamlit.io/ y vincula tu cuenta de GitHub mediante su flujo de autorización.
2. Pulsa **Create app** y elige la opción para desplegar una aplicación existente.
3. Completa estos campos:
   - Repository: `TU_USUARIO/clasificacion-segmentacion-generativa-fracturas`
   - Branch: `main`
   - Main file path: `app.py`
   - App URL: un subdominio disponible, por ejemplo `segmentacion-generativa-fracturas`.
4. En **Advanced settings**, selecciona **Python 3.12** y guarda. No configures secretos: esta aplicación no necesita credenciales externas.
5. Pulsa **Deploy**. La instalación del entorno CPU puede tardar varios minutos. Streamlit leerá requirements.txt automáticamente y construirá el entorno de ejecución. Revisa **Manage app** si hay errores.

Documentación oficial:
https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy

## 5. Pruebas de aceptación en la URL pública

- Accede a Inicio y abre las cinco secciones.
- En Casos demostrativos, ejecuta img0001148 y comprueba puntuación ~0,957114, CVAE activado y visualización de la máscara.
- Ejecuta img0000284 (puntuación ~0,140408): el CVAE no debe activarse; se trata de una fractura omitida.
- Ejecuta img0000043 (radiografía etiquetada sin fractura que activa el CVAE), para ilustrar una falsa alarma; no presentar el resultado como diagnóstico.
- Con img0001148, entra en Revisión manual, crea la copia de trabajo, marca al menos tres vértices de un polígono, arrastra un vértice, cierra el polígono y pulsa Aplicar edición manual. Comprueba que cambia el área manual y no cambia la automática. Prueba retirar un polígono, pincel/borrador y Deshacer.
- Compara con la referencia y comprueba que las métricas automáticas y manuales se muestran por separado.
- En Descargas, guarda el ZIP y comprueba las carpetas `automatica/` y `revision_manual/`.
- Prueba un JPEG/PNG público no cuadrado y la gestión de un archivo no válido.
- Guarda capturas de la página, del análisis protegido por el filtro, del editor y de la evaluación para el informe de la fase 6.

## 6. Si hay un error

- **Archivo ausente:** comprueba las rutas y que no hayas puesto app.py en una segunda carpeta. Ejecuta verificar.py desde la carpeta raíz.
- **Error de versión al instalar:** comprueba Python 3.12 y requirements.txt. Copia el primer error completo de los logs de Streamlit antes de cambiar versiones.
- **Recursos insuficientes:** Community Cloud tiene límites de CPU y memoria. La aplicación carga los modelos de forma diferida y reutiliza los cargados, limita hilos y utiliza pesos CPU; sin embargo, TensorFlow y PyTorch juntos consumen memoria. Si la nube muestra un error por recursos, no cambies los checkpoints ni los umbrales. Mide el problema en los logs; se puede optimizar el backend mediante una conversión comprobada a un motor de inferencia único o evaluar otro alojamiento conservando el resultado histórico.
- **Editor sin respuesta:** comprueba la versión exacta de Streamlit, habilita JavaScript, actualiza la página, abre herramientas del navegador y revisa errores de consola. Los cambios no confirmados se pierden al salir del editor. No confundas estos cambios con la predicción automática.

La validación local de inferencia no sustituye estas pruebas públicas. Los límites de Community Cloud pueden variar; consulta https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app.

## 7. Actualizar

Después de modificar un archivo de la carpeta local:

```bash
git status
git add .
git commit -m "Mejoras de interfaz y documentación"
git push
```

Community Cloud detecta los cambios del repositorio; abre la aplicación y repite las pruebas pertinentes. No subas .venv, credenciales, archivos de pacientes o resultados privados. El .gitignore excluye archivos locales comunes.

Al terminar, conserva para el informe: URL de GitHub, URL pública de aplicación, versión/commit usado, capturas y resultados de pruebas. No afirmes que el servicio se ha desplegado hasta verificarlo en la URL real. No afirmes validación clínica.
