"""Inferencia CPU con los checkpoints experimentales, sin recalibrar ni entrenar."""
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES","-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL","2")
os.environ.setdefault("OMP_NUM_THREADS","2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS","2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS","1")
import time
from threading import RLock
import numpy as np
from verificar import verificar,CONFIG
from preprocesamiento import SIDE

LOCK=RLock()

def cargar_clasificador():
    from tensorflow import keras
    rutas=verificar()
    net=keras.models.load_model(str(rutas["clasificacion"]),compile=False,safe_mode=True)
    if tuple(net.input_shape[1:])!=(SIDE,SIDE,3) or net.output_shape[-1]!=1 or net.count_params()!=2259265:
        raise ValueError("Arquitectura MobileNetV2 inesperada.")
    net.trainable=False
    return net

def cargar_segmentador():
    import torch
    from modelos import CVAEFracturasV2
    torch.set_num_threads(2)
    rutas=verificar()
    ck=torch.load(rutas["segmentacion"],map_location="cpu",weights_only=True)
    if (ck["base"],ck["z_ch"],ck["resolucion"],ck["epoch"])!=(24,8,SIDE,60):
        raise ValueError("Configuración CVAE inesperada.")
    model=CVAEFracturasV2(base=ck["base"],z_ch=ck["z_ch"])
    model.load_state_dict(ck["state_dict"],strict=True)
    model.eval().requires_grad_(False)
    return model

def clasificar(preparada, modelo):
    rgb=np.repeat(preparada[None,:,:,None],3,axis=3).astype("float32")
    # Rescaling está incorporado en el modelo guardado. No dividir por 255.
    with LOCK:
        p=float(np.asarray(modelo(rgb,training=False)).reshape(-1)[0])
    if not np.isfinite(p) or not 0<=p<=1: raise ValueError("Puntuación de clasificación inválida.")
    return p

def segmentar(preparada,modelo):
    import torch
    x=torch.from_numpy(preparada[None,None].astype("float32"))/255.
    with LOCK,torch.inference_mode():
        pix=torch.sigmoid(modelo.predict_logits(x))[0,0].cpu().numpy()
    if pix.shape!=(SIDE,SIDE) or not np.isfinite(pix).all(): raise ValueError("Salida CVAE inválida.")
    return pix.astype("float32")

def inferir(preparada,load_clas=cargar_clasificador,load_seg=cargar_segmentador):
    """Aplica únicamente el umbral de clasificación operativo seleccionado en validación."""
    umbrales=CONFIG["umbrales"]
    umbral=umbrales["clasificacion_operativo"]
    umbral_seg=umbrales["segmentacion"]
    start=time.perf_counter()
    p=clasificar(preparada,load_clas())
    gate=p>=umbral
    mapa=segmentar(preparada,load_seg()) if gate else None
    mask=(mapa>=umbral_seg).astype("uint8") if mapa is not None else None
    return dict(puntuacion=p,segmentacion_ejecutada=gate,mapa=mapa,mascara=mask,
                umbral_clasificacion=umbral,umbral_segmentacion=umbral_seg,segundos=time.perf_counter()-start)
