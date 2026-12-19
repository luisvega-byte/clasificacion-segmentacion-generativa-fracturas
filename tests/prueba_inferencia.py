"""Prueba de regresión con cuatro casos de la ejecución histórica."""
from pathlib import Path
import sys, json, time
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from verificar import verificar, BASE
from preprocesamiento import preparar, preparar_referencia
from inferencia import cargar_clasificador,cargar_segmentador,inferir
from visualizacion import evaluar

verify=verificar()
a=cargar_clasificador()
b=None
activaciones=0
def load_seg():
    global b,activaciones
    activaciones+=1
    if b is None:b=cargar_segmentador()
    return b
cases=json.loads((BASE/"ejemplos/esperados.json").read_text())
start=time.perf_counter()
for id_,expected in cases.items():
    raw=(BASE/"ejemplos"/(id_+".png")).read_bytes()
    _,img,g=preparar(raw)
    count=activaciones
    r=inferir(img,lambda:a,load_seg)
    err=abs(r["puntuacion"]-expected["puntuacion"])
    assert err<=1e-4, (id_,err)
    assert r["segmentacion_ejecutada"]==expected["enviado"]
    iou=None
    if expected["enviado"]:
        hist=preparar_referencia((BASE/"ejemplos"/(id_+"_salida.png")).read_bytes(),g,"Preparada (454 × 454)")
        iou=evaluar(hist,r["mascara"])["iou"]
        assert iou is not None and iou>=.99,(id_,iou)
        assert activaciones==count+1
    else:
        assert activaciones==count and r["mapa"] is None and r["mascara"] is None
    print(f'{id_}: histórica={expected["puntuacion"]:.9f} actual={r["puntuacion"]:.9f} diferencia={err:.3g} CVAE={r["segmentacion_ejecutada"]} IoU salida histórica={iou} tiempo={r["segundos"]:.2f}s',flush=True)
assert activaciones==3
print(f"OK: cuatro decisiones y tres máscaras verificadas; {time.perf_counter()-start:.2f}s.",flush=True)
