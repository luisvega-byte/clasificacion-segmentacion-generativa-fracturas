"""Prototipo académico de clasificación, segmentación y revisión manual."""
import hashlib, json, logging
from datetime import datetime, timezone
from pathlib import Path
from io import BytesIO
import streamlit as st
import numpy as np
import pandas as pd
import altair as alt
from verificar import CONFIG,BASE
from preprocesamiento import preparar, preparar_referencia, restituir, SIDE
from inferencia import cargar_clasificador,cargar_segmentador,inferir
from visualizacion import (png,superponer,mapa_color,evaluar,concordancia,morfologia,medidas,mascara_editor,exportar)
from editor_component import editor

TITLE="Clasificación y segmentación generativa de fracturas"
REPO="https://github.com/luisvega-byte/clasificacion-segmentacion-generativa-fracturas"
st.set_page_config(page_title=TITLE,page_icon="🩻",layout="wide",initial_sidebar_state="expanded")
st.markdown("<style>"+(BASE/"assets/style.css").read_text(encoding="utf-8")+"</style>",unsafe_allow_html=True)
DATA=json.loads((BASE/"datos/evaluacion.json").read_text(encoding="utf-8"))
CASOS={x["id"]:x for x in DATA["ejemplos"]}
EJ=BASE/"ejemplos"
SECTIONS=["Inicio","Analizar radiografía","Evaluación experimental","Casos demostrativos","Metodología y modelos"]
LIMIT="Prototipo académico y experimental. No constituye diagnóstico, no descarta fracturas y no debe utilizarse para decisiones clínicas."
SOURCE="FracAtlas v7 · Abedeen et al. · CC BY 4.0 · imágenes reescaladas y preparadas por el proyecto."

@st.cache_resource(show_spinner=False)
def modelo_clas(): return cargar_clasificador()
@st.cache_resource(show_spinner=False)
def modelo_seg(): return cargar_segmentador()

def pct(v):return "—" if v is None else f"{100*v:.2f} %".replace(".",",")
def fmt(v,n=4):return "—" if v is None else f"{v:.{n}f}".replace(".",",")
def nfmt(x):return f"{x:,}".replace(",",".")
def metricas(vals,cols=None):
    cs=st.columns(cols or len(vals))
    for c,(label,v) in zip(cs,vals):c.metric(label,v)
def nav(page):
    st.session_state["nav"]=page
def open_demo(id_):
    st.session_state["nav"]="Analizar radiografía"
    st.session_state["modo"]="Ejemplo del conjunto de prueba"
    st.session_state["ejemplo"]=id_
def hero(kicker,title,desc):
    st.markdown(f'<section class="hero"><div class="kicker">{kicker}</div><h1>{title}</h1><p>{desc}</p></section>',unsafe_allow_html=True)
def header(title,caption):
    st.title(title);st.caption(caption)
def show_img(array,caption=None):
    st.image(array,caption=caption,width="stretch")
def table(df): st.dataframe(df,hide_index=True,width="stretch")
def fig_asset(name,caption=None): st.image(str(BASE/"assets"/name),caption=caption,width="stretch")
def safe_error(prefix,exc):
    logging.exception("%s: %s",prefix,type(exc).__name__)
    st.error(prefix+" Verifica el formato o consulta el administrador. Los detalles técnicos están en los registros de ejecución.")

def home():
    hero("Investigación en imágenes biomédicas",TITLE,"Plataforma interactiva de análisis de imágenes biomédicas que integra técnicas de aprendizaje profundo para la clasificación y segmentación generativa de fracturas en radiografías musculoesqueléticas. Combina la arquitectura MobileNetV2 para la identificación de posibles fracturas y un autoencoder variacional condicionado (CVAE) para la delimitación de regiones de interés. Permite visualizar, explorar, comparar y editar las segmentaciones generadas, calcular métricas de correspondencia espacial y exportar los resultados del análisis.")
    st.markdown('<div role="note" style="background:#f5eae1;border-left:4px solid #ad482b;border-radius:0 8px 8px 0;padding:12px 16px;margin:0 0 12px;color:#4a342b;font-size:.9rem;line-height:1.55"><strong>Alcance experimental.</strong> Esta aplicación constituye un prototipo académico para la clasificación y segmentación generativa de fracturas en radiografías musculoesqueléticas. Sus resultados no constituyen un diagnóstico médico ni sustituyen la valoración de un profesional. Deben interpretarse mediante la inspección de la radiografía y, cuando corresponda, de la máscara generada; una clasificación negativa no descarta una fractura.</div>',unsafe_allow_html=True)
    l,r=st.columns([1.13,1],gap="large")
    with l:
        st.subheader("De la radiografía a la región de interés")
        st.write("El clasificador MobileNetV2 analiza la imagen y determina si se activa el CVAE V2. La salida espacial se puede examinar, comparar y ajustar en una copia de trabajo.")
        st.markdown("**Qué puedes hacer**")
        st.write("• Cargar una radiografía de demostración o un archivo anonimizado.\n\n• Explorar la clasificación, máscara, superposición y mapa del CVAE.\n\n• Revisar manualmente la segmentación y comparar máscaras alineadas.\n\n• Descargar resultados con trazabilidad.")
        st.button("Comenzar análisis",type="primary",on_click=nav,args=("Analizar radiografía",),width="stretch")
        st.button("Explorar casos demostrativos",on_click=nav,args=("Casos demostrativos",),width="stretch")
    with r:
        a,_,_=preparar((EJ/"img0001148.png").read_bytes())
        _,mask,_=preparar((EJ/"img0001148_salida.png").read_bytes())
        p1,p2=st.columns(2)
        with p1:show_img(a,"Radiografía preparada")
        with p2:show_img(superponer(a,(mask>0).astype(np.uint8)),"Salida histórica del CVAE")
        st.caption("Ejemplo img0001148 · "+SOURCE)
    st.divider()
    st.subheader("Contexto del proyecto")
    metricas([("Radiografías preparadas","3.924"),("Radiografías de prueba","589"),("Resolución de entrada","454 × 454"),("Modelos integrados","2")])
    st.caption("FracAtlas es el conjunto de datos de origen. La aplicación y sus modelos son un desarrollo académico independiente.")
    st.button("Consultar evaluación completa",on_click=nav,args=("Evaluación experimental",))

def input_reference(g,case):
    with st.expander("Comparar con una máscara de referencia (opcional)",expanded=False):
        st.caption("Debe representar la misma radiografía, con alineación espacial y orientación correctas. Solo se comparan en la cuadrícula de 454 × 454.")
        if case and st.checkbox("Usar referencia histórica del caso",value=True,key="refhist_"+case):
            p=EJ/(case+"_referencia.png")
            if p.is_file(): return preparar_referencia(p.read_bytes(),g,"Preparada (454 × 454)")
            st.caption("Caso etiquetado sin fractura: se utiliza una máscara vacía derivada de su etiqueta.")
            return np.zeros((SIDE,SIDE),np.uint8)
        m=st.file_uploader("Máscara binaria de referencia",type=["png"],key="ref_file")
        e=st.radio("Geometría de referencia",["Original orientada","Preparada (454 × 454)"],horizontal=True)
        if m:
            try:return preparar_referencia(m.getvalue(),g,e)
            except ValueError as exc:st.warning(str(exc));return None
    return None

def exam_tab(ref,auto,manual):
    st.subheader("Comparación espacial")
    if ref is None:
        st.caption("Añade una máscara de referencia alineada para calcular Dice, IoU y los errores por píxel.")
        return
    st.caption("Comparación sobre la cuadrícula preparada de 454 × 454. Cuando las dos máscaras están vacías, Dice e IoU se muestran como no definidos (—).")
    pred=auto if auto is not None else np.zeros((SIDE,SIDE),np.uint8)
    if auto is None:st.caption("CVAE no activado: para evaluar el procedimiento integrado se utiliza una máscara vacía.")
    p=[("Procedimiento automático",pred)]
    if manual is not None:p.append(("Revisión manual",manual))
    for label,mask in p:
        q=evaluar(ref,mask)
        st.markdown("**"+label+"**")
        metricas([("Dice",fmt(q["dice"])),("IoU",fmt(q["iou"])),("Precisión por píxel",pct(q["precision"])),("Sensibilidad por píxel",pct(q["sensibilidad"]))])
        a,b=st.columns(2)
        with a:show_img(ref*255,"Referencia")
        with b:show_img(concordancia(ref,mask),"Mapa de concordancia")
        st.markdown('<div class="legend"><span><i style="background:#36c17c"></i>Coincidencia (TP)</span><span><i style="background:#ed554b"></i>Región adicional (FP)</span><span><i style="background:#4991ed"></i>Región omitida (FN)</span><span><i style="background:#111"></i>Fondo (TN)</span></div>',unsafe_allow_html=True)
        table(pd.DataFrame([{"TP":q["TP"],"FP":q["FP"],"FN":q["FN"],"TN":q["TN"]}]))
    with st.expander("Cómo interpretar estas métricas"):
        st.write("Dice cuantifica la similitud de las regiones positivas; IoU es la intersección dividida por la unión. La precisión indica qué proporción de píxeles predichos coincide con la referencia; la sensibilidad indica qué proporción de los píxeles anotados se recupera.")
        st.latex(r"\mathrm{Dice}=\frac{2TP}{2TP+FP+FN} \qquad \mathrm{IoU}=\frac{TP}{TP+FP+FN}")
        st.caption("Una anotación aportada por el usuario no se considera automáticamente una referencia experta. La edición manual no modifica la evaluación histórica.")

def update_manual(mask,description):
    ss=st.session_state
    if ss.get("manual") is not None:
        hist=ss.setdefault("historial_manual",[])
        hist.append(ss["manual"].copy());del hist[:-12]
    ss["manual"]=(mask>0).astype(np.uint8)
    ss["revision"]+=1
    ss.setdefault("operaciones",[]).append(description);del ss["operaciones"][:-150]

def manual_tab(original,prep,g,result,alpha):
    ss=st.session_state;auto=result["mascara"]
    st.subheader("Revisión independiente de la predicción")
    st.write("Si la máscara es demasiado grande, pequeña o está desplazada, modifica una copia mediante polígonos, pincel o borrador. El CVAE, sus parámetros y su máscara original permanecen intactos.")
    if ss.get("manual") is None:
        if auto is None:st.caption("CVAE no activado. Puedes iniciar una anotación vacía e independiente.")
        if st.button("Crear copia de trabajo" if auto is not None else "Iniciar anotación vacía",type="primary"):
            update_manual(auto.copy() if auto is not None else np.zeros((SIDE,SIDE),np.uint8),"Inicio desde predicción automática" if auto is not None else "Anotación vacía");st.rerun()
        return
    c1,c2,c3=st.columns(3)
    if c1.button("Restaurar predicción",disabled=auto is None,width="stretch"):
        update_manual(auto,"Restauración desde salida automática");st.rerun()
    if c2.button("Vaciar copia",width="stretch"):
        update_manual(np.zeros((SIDE,SIDE),np.uint8),"Copia vaciada");st.rerun()
    if c3.button("Deshacer última edición aplicada",disabled=not ss.get("historial_manual"),width="stretch"):
        ss["manual"]=ss["historial_manual"].pop();ss["revision"]+=1;ss["operaciones"].append("Deshacer edición aplicada");st.rerun()
    st.caption("Edición sobre la imagen preparada. Pulsa Aplicar edición manual para confirmar los cambios antes de cambiar de pestaña. Rectángulo: delimita el área que deseas conservar y pulsa Recortar a zona; se elimina solo la máscara situada fuera del área seleccionada.")
    event=editor(prep,ss["manual"],g,f'{ss["digest"]}:{ss["revision"]}',key="mask_editor")
    commit=getattr(event,"commit",None)
    if commit and commit.get("revision")==f'{ss["digest"]}:{ss["revision"]}':
        try:
            new=mascara_editor(commit.get("mask"))
            ops=[str(x)[:100] for x in commit.get("operaciones",[])[:50]]
            update_manual(new,"; ".join(ops) or "Edición del lienzo");st.rerun()
        except Exception as exc:safe_error("No se pudo aplicar la máscara.",exc)
    with st.expander("Ajustes de la copia de trabajo",expanded=False):
        st.caption("Estas operaciones se aplican sobre la máscara manual confirmada, no sobre el CVAE. Aplica primero los cambios sin guardar del lienzo.")
        a,b=st.columns([1,1])
        with a:
            op=st.selectbox("Operación morfológica",["Ampliar","Reducir","Suavizar","Quitar regiones pequeñas"])
        with b:
            k=st.slider("Diámetro (píxeles preparados)",3,15,5,step=2)
            size=st.slider("Área mínima de región (píxeles)",1,200,12,disabled=op!="Quitar regiones pequeñas")
        if st.button("Aplicar operación a la copia"):
            update_manual(morfologia(ss["manual"],op,k,size),f"{op} · diámetro {k} · área mínima {size}");st.rerun()
        if result["mapa"] is not None:
            t=st.slider("Umbral alternativo para reconstruir la copia",.30,.90,.50,step=.05)
            st.caption("Regenera una copia desde el mapa continuo. Reemplaza la edición manual actual; conserva el resultado automático a 0,50.")
            if st.button("Reconstruir copia desde el mapa"):
                update_manual((result["mapa"]>=t).astype(np.uint8),f"Reconstrucción exploratoria a {t:.2f}");st.rerun()
    st.subheader("Comparación de máscaras")
    a,b=st.columns(2)
    with a:
        show_img(original if auto is None else superponer(original,restituir(auto,g),alpha),"Predicción original" if auto is not None else "Sin segmentación automática")
    with b:show_img(superponer(original,restituir(ss["manual"],g),alpha,color=(32,199,172)),"Edición manual confirmada")
    ma=medidas(restituir(ss["manual"],g))
    metricas([("Área editada",nfmt(ma["area"])+" px"),("Proporción",fmt(ma["porcentaje"],2)+" %"),("Regiones",str(ma["regiones"])),("Perímetro aprox.",fmt(ma["perimetro"],1)+" px")])
    if auto is not None:
        orig=medidas(restituir(auto,g));st.caption(f'Área automática: {nfmt(orig["area"])} px · diferencia manual: {ma["area"]-orig["area"]:+d} px.')
    st.caption("Morfometría 2D sobre la cuadrícula orientada original. Píxeles, no milímetros; una imagen sin calibración física no permite obtener dimensiones clínicas.")

def analyze():
    header("Analizar radiografía","Carga una imagen y ejecuta el procedimiento integrado. El editor manual es opcional.")
    st.caption("Herramienta de investigación académica. No sustituye la evaluación clínica.")
    ss=st.session_state
    mode=st.radio("Origen de la imagen",["Cargar archivo","Ejemplo del conjunto de prueba"],horizontal=True,key="modo")
    raw=None;case=None
    if mode=="Cargar archivo":
        u=st.file_uploader("Radiografía anonimizada",type=["png","jpg","jpeg"],help="PNG/JPEG de 8 bits, máximo 15 MiB y 16 millones de píxeles. No DICOM.",key="imagen")
        if u:raw=u.getvalue()
        st.caption("Utiliza imágenes de demostración o anonimizadas, sin datos identificables.")
    else:
        case=st.selectbox("Caso demostrativo",list(CASOS),format_func=lambda s:f"{s} · {CASOS[s]['descripcion']}",key="ejemplo")
        raw=(EJ/(case+".png")).read_bytes()
        st.caption(SOURCE)
    if raw is None:
        if ss.get("digest"):ss.pop("digest",None);ss.pop("resultado",None);ss.pop("manual",None)
        st.caption("Selecciona una radiografía para comenzar.")
        return
    digest=hashlib.sha256(raw).hexdigest()
    try: original,prep,g=preparar(raw)
    except ValueError as exc:
        ss.pop("resultado",None);ss.pop("digest",None);st.error(str(exc));return
    if ss.get("digest")!=digest:
        ss.update(digest=digest,resultado=None,manual=None,revision=0,historial_manual=[],operaciones=[])
    st.markdown("### Entrada y preparación")
    a,b,c=st.columns([1,1,.9],gap="large")
    with a:show_img(original,f"Original orientada · {g.ancho} × {g.alto} px")
    with b:show_img(prep,"Entrada del modelo · 454 × 454 px")
    with c:
        st.markdown("**Transformaciones**")
        st.write("Escala de grises, redimensionamiento proporcional y relleno centrado. El clasificador recibe tres canales; el CVAE recibe un canal normalizado.")
        st.caption("El procesamiento conserva la relación de aspecto.")
    ref=input_reference(g,case)
    referencia=CONFIG["umbrales"]["clasificacion_operativo"]
    anterior=ss.get("resultado")
    if anterior is not None and anterior.get("umbral_clasificacion",referencia)!=referencia:
        ss.update(resultado=None,manual=None,revision=ss.get("revision",0)+1,historial_manual=[],operaciones=[])
        st.caption("El análisis anterior utilizó otro umbral. Ejecuta nuevamente para obtener el resultado con el umbral operativo.")
    if st.button("Ejecutar clasificación y segmentación",type="primary",width="stretch"):
        ss.update(resultado=None,manual=None,revision=ss.get("revision",0)+1,historial_manual=[],operaciones=[])
        with st.spinner("Ejecutando modelos originales en CPU…"):
            try:ss["resultado"]=inferir(prep,modelo_clas,modelo_seg)
            except Exception as exc:safe_error("No se pudo ejecutar el procedimiento.",exc)
    r=ss.get("resultado")
    if r is None:return
    st.divider();st.subheader("Resultado de clasificación")
    positive=r["segmentacion_ejecutada"]
    umbral_aplicado=r.get("umbral_clasificacion",referencia)
    m=st.columns(4)
    m[0].metric("Decisión del modelo","Positiva" if positive else "Negativa")
    m[1].metric("Puntuación de fractura",pct(r["puntuacion"]))
    m[2].metric("Umbral operativo",fmt(umbral_aplicado,2))
    m[3].metric("CVAE","Activado" if positive else "No activado")
    st.progress(float(r["puntuacion"]),text="Puntuación del clasificador (0 a 1)")
    if not positive: st.caption(f"CVAE no activado: la puntuación es inferior al umbral de {fmt(umbral_aplicado,2)}. Una clasificación negativa no descarta una fractura.")
    st.caption(f'Puntuación no calibrada como probabilidad clínica. Duración de inferencia y carga: {r["segundos"]:.2f} s.')
    alpha=st.slider("Opacidad de la superposición",.15,.85,.45,step=.05,key="opacidad")
    # Pestañas como radio: solo se construye la función visible, reduce transferencias.
    tab=st.radio("Explorar resultado",["Visualización","Revisión manual","Comparación con referencia","Descargas"],horizontal=True,key="resultado_tab")
    automatic=r["mascara"]
    if tab=="Visualización":
        if automatic is None:
            show_img(original,"Radiografía analizada · sin máscara automática")
        else:
            restored=restituir(automatic,g)
            c1,c2,c3=st.columns(3)
            with c1:show_img(original,"Radiografía")
            with c2:show_img(restored*255,"Máscara binaria generada")
            with c3:show_img(superponer(original,restored,alpha),"Región sugerida por el CVAE")
            with st.expander("Mapa continuo y contorno"):
                l,rr=st.columns(2)
                with l:show_img(mapa_color(r["mapa"]),"Salida continua · 454 × 454")
                with rr:show_img(superponer(original,restored,.90,contorno=True),"Contorno de salida")
                st.caption("El mapa es la salida del CVAE anterior a la binarización; no es una explicación causal del clasificador.")
            ms=medidas(restored)
            metricas([("Área sugerida",nfmt(ms["area"])+" px"),("Área / imagen",fmt(ms["porcentaje"],2)+" %"),("Regiones conectadas",str(ms["regiones"]))])
            st.caption("Mediciones de la cuadrícula orientada original; no representan dimensiones físicas.")
    elif tab=="Revisión manual":manual_tab(original,prep,g,r,alpha)
    elif tab=="Comparación con referencia":exam_tab(ref,automatic,ss.get("manual"))
    else:
        st.subheader("Exportación del análisis")
        st.caption("El archivo incluye, por separado, la salida automática, la edición manual confirmada (si existe), la referencia y los metadatos. No incluye nombre de paciente.")
        manual=ss.get("manual")
        auto_real=automatic if automatic is not None else np.zeros((SIDE,SIDE),np.uint8)
        registro={"proyecto":TITLE,"fecha_utc":datetime.now(timezone.utc).isoformat(),
            "sha256_entrada":digest,"caso_demostrativo":case,"geometria":g.dict(),"puntuacion":r["puntuacion"],
            "activacion_cvae":positive,"umbrales":{**CONFIG["umbrales"],"clasificacion_aplicado":umbral_aplicado,"segmentacion":r.get("umbral_segmentacion",CONFIG["umbrales"]["segmentacion"])},"modelos":CONFIG["modelos"],
            "medidas_auto":medidas(restituir(automatic,g)) if automatic is not None else None,
            "medidas_manual":medidas(restituir(manual,g)) if manual is not None else None,
            "metricas_procedimiento":evaluar(ref,auto_real) if ref is not None else None,
            "metricas_manual":evaluar(ref,manual) if ref is not None and manual is not None else None,
            "operaciones_manual":ss.get("operaciones",[]),"alcance":LIMIT,
            "convencion_negativa":"Máscara vacía únicamente para evaluar omisión" if automatic is None else None}
        st.download_button("Descargar análisis completo (.zip)",exportar(r,original,prep,g,manual,ref,registro,alpha),"analisis_fracturas.zip","application/zip",type="primary")
        if automatic is not None:
            c,d=st.columns(2)
            c.download_button("Máscara automática PNG",png(restituir(automatic,g)*255),"mascara_automatica.png","image/png")
            d.download_button("Superposición automática PNG",png(superponer(original,restituir(automatic,g),alpha)),"superposicion_automatica.png","image/png")
        if manual is not None:st.download_button("Máscara manual PNG",png(restituir(manual,g)*255),"mascara_manual.png","image/png")
        st.download_button("Registro JSON",json.dumps(registro,ensure_ascii=False,indent=2,allow_nan=False),"registro.json","application/json")

def dashboard():
    header("Evaluación experimental","Resultados históricos de la fase 5 · conjunto de prueba FracAtlas · 29/11/2026. Las métricas corresponden al conjunto de prueba, no a la imagen cargada.")
    metricas([("Radiografías preparadas","3.924"),("Con fractura en prueba","103"),("Sin fractura en prueba","486"),("Total prueba","589")])
    with st.expander("Particiones y composición de los datos"):
        df=pd.DataFrame(DATA["particiones"]);df["Total"]=df.sin_fractura+df.con_fractura;table(df.rename(columns={"particion":"Partición","sin_fractura":"Sin fractura","con_fractura":"Con fractura"}))
        melt=df.melt(id_vars="particion",value_vars=["sin_fractura","con_fractura"],var_name="Clase",value_name="Radiografías");melt["Clase"]=melt.Clase.map({"sin_fractura":"Sin fractura","con_fractura":"Con fractura"})
        st.altair_chart(alt.Chart(melt).mark_bar(cornerRadiusTopLeft=3,cornerRadiusTopRight=3).encode(x=alt.X("particion:N",title="Partición",sort=["Entrenamiento","Validación","Prueba"]),y="Radiografías:Q",color=alt.Color("Clase:N",scale=alt.Scale(range=["#ad482b","#695d53"]),legend=alt.Legend(orient="top")),tooltip=["Clase","Radiografías"]),width="stretch")
    st.subheader("Clasificación")
    corte=st.radio("Umbral evaluado históricamente",[0.41,.50],format_func=lambda x:fmt(x,2),horizontal=True)
    cl=next(x for x in DATA["clasificacion"] if x["umbral"]==corte)
    metricas([("Exactitud",pct(cl["accuracy"])),("Sensibilidad",pct(cl["recall"])),("Precisión",pct(cl["precision"])),("ROC-AUC",fmt(cl["roc_auc"]))])
    l,r=st.columns([1,1.1])
    with l:
        st.markdown("**Matriz de confusión**")
        d=pd.DataFrame([{"Referencia":"Sin fractura","Predicción":"Sin fractura","n":cl["TN"]},{"Referencia":"Sin fractura","Predicción":"Con fractura","n":cl["FP"]},{"Referencia":"Con fractura","Predicción":"Sin fractura","n":cl["FN"]},{"Referencia":"Con fractura","Predicción":"Con fractura","n":cl["TP"]}])
        base=alt.Chart(d).encode(x=alt.X("Predicción:N",sort=["Sin fractura","Con fractura"]),y=alt.Y("Referencia:N",sort=["Sin fractura","Con fractura"]))
        st.altair_chart(base.mark_rect().encode(color=alt.Color("n:Q",scale=alt.Scale(scheme="oranges"),legend=None),tooltip=["Referencia","Predicción","n"])+base.mark_text(fontSize=20,fontWeight="bold").encode(text="n:Q",color=alt.condition(alt.datum.n>200,alt.value("white"),alt.value("#382820"))),width="stretch")
    with r:
        table(pd.DataFrame([{"Indicador":"Especificidad","Valor":pct(cl["TN"]/(cl["TN"]+cl["FP"]))},{"Indicador":"F1","Valor":fmt(cl["f1"])},{"Indicador":"F2","Valor":fmt(cl["f2"])},{"Indicador":"Exactitud equilibrada","Valor":pct(cl["balanced_accuracy"])},{"Indicador":"Average Precision","Valor":fmt(cl["average_precision"])}]))
        st.write("El umbral de 0,41 recuperó 4 radiografías fracturadas adicionales respecto a 0,50, a costa de 14 falsas alarmas adicionales. Se conserva el umbral operativo de validación.")
    st.divider();st.subheader("Correspondencia espacial")
    seg=pd.DataFrame([{"Configuración":name,"Dice":DATA[k]["dice_macro"],"IoU":DATA[k]["iou_macro"]} for k,name in [("cvae_aislado_en_fracturas","CVAE aislado"),("pipeline_041","Integrado · 0,41"),("pipeline_050","Integrado · 0,50")]])
    melt=seg.melt(id_vars="Configuración",var_name="Métrica",value_name="Resultado")
    st.altair_chart(alt.Chart(melt).mark_bar(cornerRadiusTopLeft=4,cornerRadiusTopRight=4).encode(x=alt.X("Configuración:N",sort=seg.Configuración.tolist(),title=None),xOffset="Métrica:N",y=alt.Y("Resultado:Q",scale=alt.Scale(domain=[0,1])),color=alt.Color("Métrica:N",scale=alt.Scale(range=["#ad482b","#d5a16b"]),legend=alt.Legend(orient="top")),tooltip=["Configuración","Métrica",alt.Tooltip("Resultado:Q",format=".4f")]),width="stretch")
    st.caption("Promedio macro sobre 103 radiografías fracturadas. Los casos omitidos por el clasificador cuentan como máscaras vacías.")
    with st.expander("Distribución de Dice e IoU y comparación por imagen"):
        fig_asset("distribucion.png","CVAE aislado")
        fig_asset("comparacion.png","Comparación de escenarios")
    st.subheader("Propagación de errores · umbral 0,41")
    q=DATA["casos_positivos"];metricas([("Con algún solapamiento",str(q["con_solapamiento"])),("Sin solapamiento",str(q["sin_solapamiento"])),("Fracturas omitidas",str(q["omitidas"])),("Falsas alarmas con máscara","47")])
    f=pd.DataFrame([{"Efecto":"Con solapamiento","Radiografías":q["con_solapamiento"]},{"Efecto":"Sin solapamiento","Radiografías":q["sin_solapamiento"]},{"Efecto":"Omitidas por clasificación","Radiografías":q["omitidas"]}])
    st.altair_chart(alt.Chart(f).mark_bar(cornerRadiusEnd=4).encode(y=alt.Y("Efecto:N",sort=f.Efecto.tolist(),title=None),x=alt.X("Radiografías:Q",scale=alt.Scale(domain=[0,103])),color=alt.Color("Efecto:N",scale=alt.Scale(domain=f.Efecto.tolist(),range=["#92723b","#dc9c4e","#a04239"]),legend=None),tooltip=["Efecto","Radiografías"]),width="stretch")
    st.write("67 de 103 fracturas tuvieron alguna coincidencia espacial. Una coincidencia no garantiza delimitación correcta. El Dice macro pasó de 0,4311 a 0,3457 tras aplicar el filtro.")
    with st.expander("Evaluación global por píxel · 589 radiografías"):
        m=DATA["matriz_pixel_con_referencia_vacia_derivada_para_negativas"][0]
        metricas([("Dice micro",fmt(m["dice_micro"])),("IoU micro",fmt(m["iou_micro"])),("Precisión global",pct(m["precision_pixel"])),("Sensibilidad global",pct(m["recall_pixel"]))])
        st.caption("Las radiografías etiquetadas sin fractura se tratan como referencias vacías derivadas. El micro promedio suma los píxeles sobre el conjunto completo.")
    with st.expander("Incertidumbre · intervalos de confianza del 95 %"):
        df=pd.DataFrame(DATA["intervalos"]);df[["estimacion","inferior","superior"]]=df[["estimacion","inferior","superior"]].round(5);table(df)
        st.caption("Wilson para proporciones; bootstrap emparejado de 10.000 remuestreos para Dice. Incertidumbre interna por imagen, no por paciente ni validación externa.")
    with st.expander("Desempeño según región anatómica y área anotada"):
        for t,key in [("Región anatómica","regiones"),("Área en píxeles de referencia","area")]:
            st.markdown("**"+t+"**");df=pd.DataFrame(DATA[key]);df[["sensibilidad","dice_aislado","dice_integrado"]]=df[["sensibilidad","dice_aislado","dice_integrado"]].round(5);table(df)
        st.caption("Las etiquetas anatómicas pueden solaparse. Cadera y hombro tienen tamaños de muestra reducidos. El área se expresa en píxeles preparados.")
    st.caption("Alcance de la evaluación: análisis interno del conjunto de prueba, consultado durante el desarrollo. No se ha demostrado validación clínica ni independencia por paciente.")

def demos():
    header("Casos demostrativos","Cuatro casos reales del conjunto de prueba para explorar el comportamiento del procedimiento.")
    st.caption(SOURCE)
    for i,(id_,v) in enumerate(CASOS.items()):
        with st.container(border=True):
            l,r=st.columns([1.0,1.25],gap="large")
            with l:
                original,_,_=preparar((EJ/(id_+".png")).read_bytes())
                pred=EJ/(id_+"_salida.png")
                pa,pb=st.columns(2)
                with pa:show_img(original,"Entrada")
                with pb:
                    if pred.is_file():
                        _,mm,_=preparar(pred.read_bytes());show_img(superponer(original,(mm>0).astype(np.uint8)),"Salida histórica")
                    else:show_img(original,"CVAE no activado")
            with r:
                st.subheader(v["descripcion"]);st.caption(id_)
                st.write(f"Etiqueta: {'con fractura' if v['etiqueta'] else 'sin fractura'} · puntuación histórica: {fmt(v['puntuacion'],6)}")
                st.write("CVAE activado" if v["segmentacion"] else "CVAE no activado")
                if v["dice"] is not None:st.write(f"Dice integrado: {fmt(v['dice'])} · IoU: {fmt(v['iou'])}")
                else:st.caption("Sin métrica espacial individual en la evaluación de las radiografías positivas.")
                st.button("Ejecutar este caso",key="abrir_"+id_,on_click=open_demo,args=(id_,),type="primary")
    st.caption("Las imágenes son ejemplos del conjunto FracAtlas v7, adaptadas a 454 × 454. Las salidas históricas se identifican como tales; el análisis ejecuta los modelos reales.")

def methodology():
    header("Metodología y modelos","Fundamentos, datos de origen, decisiones de inferencia y trazabilidad.")
    st.subheader("Procedimiento integrado")
    l,r=st.columns([1.25,1])
    with l:
        st.markdown("**MobileNetV2 · clasificación**")
        st.write("Aprendizaje por transferencia con pesos ImageNet; modelo seleccionado en 454 × 454. La escala de intensidad forma parte de la arquitectura guardada. El umbral operativo definitivo es 0,41, seleccionado sobre el conjunto de validación. El umbral 0,50 se conserva únicamente para la comparación histórica de clasificación.")
        st.markdown("**CVAE V2 · segmentación generativa**")
        st.write("Autoencoder variacional condicionado. Entrada de un canal normalizado a [0, 1]. Usa la media del prior condicionado, sin conocer la máscara de referencia durante inferencia. La salida se binariza a 0,50.")
        metricas([("Parámetros MobileNetV2","2.259.265"),("Parámetros CVAE","2.403.921")])
    with r:fig_asset("diagrama.png","Procedimiento de inferencia · representación esquemática")
    st.subheader("Desarrollo mediante CRISP-DM")
    table(pd.DataFrame([("Comprensión del negocio","Definición del alcance y objetivos experimentales."),("Comprensión de datos","Auditoría de imágenes, etiquetas y anotaciones COCO."),("Preparación","Depuración, máscaras binarias, particiones comunes y adaptación a 454 × 454."),("Modelamiento","MobileNetV2, CVAE V2 y selección de configuraciones."),("Evaluación","Análisis individual e integrado, incertidumbre y errores."),("Despliegue","Aplicación de inferencia; revisión manual y exportación separadas.")],columns=["Fase","Actividades"]))
    st.subheader("Datos y referencias")
    st.write("FracAtlas v7 es un conjunto público de radiografías musculoesqueléticas. Las imágenes y máscaras utilizadas en las demostraciones se adaptaron a 454 × 454. Los autores del conjunto de datos no son los autores de esta aplicación.")
    st.markdown("[Artículo FracAtlas](https://doi.org/10.1038/s41597-023-02432-4) · [Conjunto de datos v7](https://doi.org/10.6084/m9.figshare.22363012.v7) · [Licencia CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)")
    st.markdown("[MobileNetV2](https://doi.org/10.1109/CVPR.2018.00474) · [CVAE de Sohn et al.](https://proceedings.neurips.cc/paper/2015/hash/8d55a249e6baa5c06772297520da2051-Abstract.html) · [CRISP-DM](https://public.dhe.ibm.com/software/analytics/spss/documentation/modeler/14.2/fr/CRISP-DM.pdf)")
    with st.expander("Identificación de checkpoints"):
        st.markdown(f"Los pesos originales y el código fuente están disponibles en el [repositorio del proyecto en GitHub]({REPO}). Consulta también la [carpeta de checkpoints]({REPO}/tree/main/weights).")
        for key,m in CONFIG["modelos"].items():
            st.markdown("**"+("Clasificación · MobileNetV2" if key=="clasificacion" else "Segmentación · CVAE V2")+"**")
            st.code(m["archivo"])
            st.markdown(f"[Acceder al checkpoint en GitHub]({REPO}/blob/main/{m['archivo']})")
            st.caption("SHA-256")
            st.code(m["sha256"])
    st.divider()
    st.subheader("Autoría y contacto")
    st.markdown("**Autor:** Luis Eduardo Vega Romero  \n**Institución:** Universidad del Cauca  \n**Correo:** [luisvega@unicauca.edu.co](mailto:luisvega@unicauca.edu.co)")
    st.caption("Proyecto académico independiente · Investigación experimental.")


with st.sidebar:
    st.markdown("## Análisis de fracturas")
    st.caption("MobileNetV2 + CVAE V2")
    st.radio("Navegación",SECTIONS,key="nav",label_visibility="collapsed")
page=st.session_state.get("nav","Inicio")
{"Inicio":home,"Analizar radiografía":analyze,"Evaluación experimental":dashboard,"Casos demostrativos":demos,"Metodología y modelos":methodology}[page]()
st.divider();st.caption("Clasificación y segmentación generativa de fracturas · Prototipo académico de investigación.")
