"""Verificación de integridad sin dependencias externas y sin deserializar el modelo."""
from pathlib import Path
from hashlib import sha256
import json, zipfile

BASE = Path(__file__).resolve().parent
CONFIG = json.loads((BASE/'configuracion.json').read_text(encoding='utf-8'))

def verificar():
    rutas = {}
    for tarea, item in CONFIG['modelos'].items():
        archivo = BASE / item['archivo']
        if not archivo.is_file() or archivo.stat().st_size != item['bytes']:
            raise ValueError(f'Archivo ausente o tamaño incorrecto: {archivo.name}')
        with archivo.open('rb') as f:
            h = sha256()
            for b in iter(lambda: f.read(1024 * 1024), b''):
                h.update(b)
        if h.hexdigest() != item['sha256']:
            raise ValueError(f'SHA-256 incorrecto: {archivo.name}')
        with zipfile.ZipFile(archivo) as z:
            if z.testzip() is not None:
                raise ValueError(f'Contenedor dañado: {archivo.name}')
            if tarea=='clasificacion':
                m = json.loads(z.read('config.json'))['config']
                if m['name'] != item['arquitectura'] or 'model.weights.h5' not in z.namelist():
                    raise ValueError('Modelo de clasificación diferente')
            elif not any(a.endswith('/data.pkl') for a in z.namelist()):
                raise ValueError('Falta el índice del checkpoint de PyTorch')
        rutas[tarea] = archivo
    return rutas

if __name__=='__main__':
    for tarea, ruta in verificar().items():
        print(tarea, ruta.name, 'OK', CONFIG['modelos'][tarea]['sha256'])
