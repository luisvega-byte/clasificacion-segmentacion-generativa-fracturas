"""Componente Streamlit v2: edición de máscara y confirmación de cambios."""
from pathlib import Path
import streamlit as st
from visualizacion import data_url
BASE=Path(__file__).resolve().parent/"editor"
COMP=st.components.v2.component("editor_fracturas",
    html=(BASE/"editor.html").read_text(encoding="utf-8"),
    css=(BASE/"editor.css").read_text(encoding="utf-8"),
    js=(BASE/"editor.js").read_text(encoding="utf-8"))
def editor(imagen,mask,g,revision,key):
    return COMP(data={"image":data_url(imagen),"mask":data_url(mask*255),
                      "revision":revision,"sx":g.ancho/g.ancho_contenido,"sy":g.alto/g.alto_contenido},
                key=key,on_commit_change=lambda:None)
