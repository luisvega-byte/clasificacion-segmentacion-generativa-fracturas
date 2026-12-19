"""Funciones puras para revisión y exportación. No alteran la predicción original."""
from io import BytesIO
import base64,json,zipfile
import numpy as np
import cv2
from PIL import Image
from preprocesamiento import SIDE,restituir

def png(a):
    b=BytesIO();Image.fromarray(np.asarray(a,dtype=np.uint8)).save(b,format="PNG");return b.getvalue()

def data_url(a):
    return "data:image/png;base64,"+base64.b64encode(png(a)).decode("ascii")

def mascara_editor(payload):
    if not isinstance(payload,str) or not payload.startswith("data:image/png;base64,") or len(payload)>2_000_000:
        raise ValueError("Máscara del editor inválida.")
    b=base64.b64decode(payload.split(",",1)[1],validate=True)
    with Image.open(BytesIO(b)) as im:
        if im.size!=(SIDE,SIDE) or im.format!="PNG": raise ValueError("Geometría del editor incorrecta.")
        a=np.array(im.convert("L"))
    return (a>=128).astype(np.uint8)

def superponer(im,mask,alpha=.45,contorno=False,color=(238,116,42)):
    m=mask.astype(bool)
    if contorno:
        m=m & ~cv2.erode(m.astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)
    rgb=np.repeat(im[:,:,None],3,axis=2)
    rgb[m]=np.clip((1-alpha)*rgb[m]+alpha*np.array(color),0,255).astype(np.uint8)
    return rgb

def mapa_color(mapa):
    return cv2.cvtColor(cv2.applyColorMap(np.uint8(np.clip(mapa,0,1)*255),cv2.COLORMAP_VIRIDIS),cv2.COLOR_BGR2RGB)

def evaluar(ref,mask):
    a=ref.astype(bool);b=mask.astype(bool)
    if a.shape!=b.shape: raise ValueError("Geometrías distintas.")
    tp=int(np.count_nonzero(a&b));fp=int(np.count_nonzero(~a&b));fn=int(np.count_nonzero(a&~b));tn=int(a.size-tp-fp-fn)
    return dict(TP=tp,FP=fp,FN=fn,TN=tn,dice=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
                iou=tp/(tp+fp+fn) if tp+fp+fn else None,
                precision=tp/(tp+fp) if tp+fp else None, sensibilidad=tp/(tp+fn) if tp+fn else None)

def concordancia(ref,mask):
    a=ref.astype(bool);b=mask.astype(bool);out=np.zeros((*a.shape,3),np.uint8)
    out[a&b]=(54,193,124);out[~a&b]=(237,85,75);out[a&~b]=(73,145,237)
    return out

def morfologia(mask,operacion,tam=5,min_area=12):
    a=(mask>0).astype(np.uint8);k=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(tam,tam))
    if operacion=="Ampliar": return cv2.dilate(a,k)
    if operacion=="Reducir": return cv2.erode(a,k)
    if operacion=="Suavizar": return cv2.morphologyEx(cv2.morphologyEx(a,cv2.MORPH_OPEN,k),cv2.MORPH_CLOSE,k)
    if operacion=="Quitar regiones pequeñas":
        n,labels,stats,_=cv2.connectedComponentsWithStats(a,connectivity=8)
        out=np.zeros_like(a)
        for i in range(1,n):
            if stats[i,cv2.CC_STAT_AREA]>=min_area:out[labels==i]=1
        return out
    raise ValueError("Operación desconocida.")

def medidas(mask):
    a=(mask>0).astype(np.uint8);n,_,stats,_=cv2.connectedComponentsWithStats(a,connectivity=8)
    contornos,_=cv2.findContours(a,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    yy,xx=np.nonzero(a)
    return dict(area=int(a.sum()),porcentaje=float(100*a.mean()),regiones=int(n-1),
                perimetro=float(sum(cv2.arcLength(c,True) for c in contornos)),
                ancho=int(xx.max()-xx.min()+1) if len(xx) else 0,
                alto=int(yy.max()-yy.min()+1) if len(yy) else 0)

def exportar(result,original,preparada,g,manual,ref,registro,alpha=.45):
    """Paquete de análisis; resultados automáticos y manuales siempre en archivos separados."""
    out=BytesIO()
    with zipfile.ZipFile(out,"w",compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("radiografia_preparada.png",png(preparada))
        auto=result["mascara"]
        if auto is not None:
            z.writestr("automatica/mascara_454.png",png(auto*255))
            z.writestr("automatica/mascara_original.png",png(restituir(auto,g)*255))
            z.writestr("automatica/mapa_continuo.png",png(np.uint8(result["mapa"]*255)))
            z.writestr("automatica/superposicion.png",png(superponer(original,restituir(auto,g),alpha)))
        if manual is not None:
            z.writestr("revision_manual/mascara_454.png",png(manual*255))
            z.writestr("revision_manual/mascara_original.png",png(restituir(manual,g)*255))
            z.writestr("revision_manual/superposicion.png",png(superponer(original,restituir(manual,g),alpha)))
        if ref is not None:z.writestr("referencia/mascara_454.png",png(ref*255))
        z.writestr("registro.json",json.dumps(registro,ensure_ascii=False,indent=2,allow_nan=False))
    return out.getvalue()
