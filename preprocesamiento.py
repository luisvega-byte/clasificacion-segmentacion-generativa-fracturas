"""Geometría de entrada. Conserva el letterbox de la fase 3 y la escala de grises."""
from dataclasses import dataclass, asdict
from io import BytesIO
from pathlib import Path
from PIL import Image, ImageOps
import numpy as np
import cv2

SIDE=454
MAX_BYTES=15*1024*1024
MAX_PIXELS=16_000_000
@dataclass(frozen=True)
class Geometria:
    ancho:int
    alto:int
    ancho_contenido:int
    alto_contenido:int
    izquierda:int
    arriba:int
    lado:int=SIDE
    def dict(self): return asdict(self)

def leer_imagen(raw:bytes, *, mascara=False):
    if not raw or len(raw)>MAX_BYTES: raise ValueError("El archivo está vacío o supera 15 MiB.")
    try:
        with Image.open(BytesIO(raw)) as im:
            if im.format not in (("PNG",) if mascara else ("PNG","JPEG")):
                raise ValueError("La máscara debe ser PNG; la radiografía debe ser PNG o JPEG.")
            if im.width*im.height>MAX_PIXELS:
                raise ValueError("La imagen supera 16 millones de píxeles.")
            if getattr(im,"n_frames",1)!=1 or im.mode not in (("1","L") if mascara else ("L","RGB")):
                raise ValueError("Se requiere una imagen de un solo cuadro, en escala de grises o RGB de 8 bits." if not mascara else "Se requiere una máscara binaria de un solo canal.")
            im=ImageOps.exif_transpose(im)
            return np.array(im.convert("L"),dtype=np.uint8)
    except (OSError,Image.DecompressionBombError) as exc: raise ValueError("No se pudo abrir la imagen.") from exc

def geometria(ancho,alto):
    if min(ancho,alto)<=0: raise ValueError("Dimensiones inválidas.")
    escala=min(SIDE/ancho,SIDE/alto)
    w=max(1,min(SIDE,round(ancho*escala)));h=max(1,min(SIDE,round(alto*escala)))
    return Geometria(ancho,alto,w,h,(SIDE-w)//2,(SIDE-h)//2)

def letterbox(arr,g,*,mascara=False):
    if arr.shape!=(g.alto,g.ancho): raise ValueError("La máscara o imagen no coincide con la geometría original orientada.")
    if arr.shape==(SIDE,SIDE): return arr.copy()
    interp=cv2.INTER_NEAREST if mascara else (cv2.INTER_AREA if g.ancho_contenido<g.ancho or g.alto_contenido<g.alto else cv2.INTER_LINEAR)
    resized=cv2.resize(arr,(g.ancho_contenido,g.alto_contenido),interpolation=interp)
    out=np.zeros((SIDE,SIDE),dtype=arr.dtype)
    out[g.arriba:g.arriba+g.alto_contenido,g.izquierda:g.izquierda+g.ancho_contenido]=resized
    return out

def preparar(raw):
    original=leer_imagen(raw);g=geometria(original.shape[1],original.shape[0])
    return original,letterbox(original,g),g

def preparar_referencia(raw,g,espacio):
    a=leer_imagen(raw,mascara=True)
    unique=np.unique(a)
    if not np.all(np.isin(unique,[0,1,255])) or (1 in unique and 255 in unique):
        raise ValueError("La referencia debe ser una máscara binaria con valores 0/1 o 0/255.")
    b=(a>0).astype(np.uint8)
    if espacio=="Preparada (454 × 454)":
        if b.shape!=(SIDE,SIDE): raise ValueError("La máscara preparada debe medir 454 × 454.")
        return b
    return letterbox(b,g,mascara=True)

def restituir(mask,g):
    if mask.shape!=(SIDE,SIDE): raise ValueError("Se esperaba una máscara de 454 × 454.")
    rec=mask[g.arriba:g.arriba+g.alto_contenido,g.izquierda:g.izquierda+g.ancho_contenido]
    if rec.shape==(g.alto,g.ancho): return rec.copy()
    return cv2.resize(rec,(g.ancho,g.alto),interpolation=cv2.INTER_NEAREST)
