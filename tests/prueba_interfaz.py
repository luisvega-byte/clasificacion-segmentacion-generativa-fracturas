"""Prueba Python de la interfaz. El componente JS se verifica aparte en navegador."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from streamlit.testing.v1 import AppTest
import numpy as np

at=AppTest.from_file(str(Path(__file__).resolve().parents[1]/"app.py"),default_timeout=120)
def check(name):
    assert len(at.exception)==0, [e.message for e in at.exception]
    print(name,"OK",flush=True)
def nav(name):
    at.radio(key="nav").set_value(name).run()
    check(name)
at.run();check("Inicio")
nav("Evaluación experimental")
nav("Metodología y modelos")
nav("Casos demostrativos")
at.button(key="abrir_img0001148").click().run();check("Caso seleccionado")
assert at.selectbox(key="ejemplo").value=="img0001148"
next(b for b in at.button if b.label=="Ejecutar clasificación y segmentación").click().run();check("Inferencia integrada")
auto=at.session_state["resultado"]["mascara"].copy()
assert at.session_state["resultado"]["segmentacion_ejecutada"]
at.radio(key="resultado_tab").set_value("Comparación con referencia").run();check("Comparación")
at.radio(key="resultado_tab").set_value("Revisión manual").run();check("Revisión inicial")
next(b for b in at.button if b.label=="Crear copia de trabajo").click().run();check("Editor y copia de trabajo")
assert np.array_equal(at.session_state["manual"],auto)
next(b for b in at.button if b.label=="Vaciar copia").click().run();check("Copia vaciada")
assert at.session_state["manual"].sum()==0
assert np.array_equal(at.session_state["resultado"]["mascara"],auto)
next(b for b in at.button if b.label=="Deshacer última edición aplicada").click().run();check("Deshacer")
assert np.array_equal(at.session_state["manual"],auto)
next(b for b in at.button if b.label=="Aplicar operación a la copia").click().run();check("Morfología")
assert not np.array_equal(at.session_state["manual"],auto)
assert np.array_equal(at.session_state["resultado"]["mascara"],auto)
at.radio(key="resultado_tab").set_value("Descargas").run();check("Descargas")
at.selectbox(key="ejemplo").set_value("img0000284").run();check("Cambiar imagen")
assert at.session_state["resultado"] is None and at.session_state["manual"] is None
next(b for b in at.button if b.label=="Ejecutar clasificación y segmentación").click().run();check("Clasificación negativa")
assert not at.session_state["resultado"]["segmentacion_ejecutada"]
assert at.session_state["resultado"]["mascara"] is None
print("Todas las comprobaciones de interfaz Python superadas.",flush=True)
