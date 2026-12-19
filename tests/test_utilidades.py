"""Pruebas básicas reproducibles, sin cargar los modelos."""
from pathlib import Path
from io import BytesIO
import json,sys,unittest,zipfile
import numpy as np
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from preprocesamiento import preparar,preparar_referencia,restituir,SIDE
from visualizacion import evaluar,medidas,morfologia,mascara_editor,data_url,exportar,png

class TestUtilidades(unittest.TestCase):
    def test_preparacion(self):
        arr=np.full((50,80),128,np.uint8)
        orig,x,g=preparar(png(arr))
        self.assertEqual(x.shape,(SIDE,SIDE))
        self.assertEqual(g.ancho_contenido,454)
        self.assertEqual(g.alto_contenido,284)
        self.assertEqual(g.arriba,85)
        self.assertEqual(int(x[0,0]),0)
        self.assertEqual(int(x[85,0]),128)
        np.testing.assert_array_equal(orig,arr)
        np.testing.assert_array_equal(restituir(x,g),arr)

    def test_referencia(self):
        raw=png(np.zeros((50,80),np.uint8));_,_,g=preparar(raw)
        mask=np.zeros((50,80),np.uint8);mask[10:15,20:30]=255
        r=preparar_referencia(png(mask),g,"Original orientada")
        self.assertEqual(r.shape,(454,454));self.assertEqual(r.max(),1)
        with self.assertRaises(ValueError):preparar_referencia(png(mask),g,"Preparada (454 × 454)")
        with self.assertRaises(ValueError):preparar_referencia(png(np.full_like(mask,128)),g,"Original orientada")

    def test_metricas(self):
        a=np.array([[1,1],[0,0]],np.uint8);b=np.array([[1,0],[1,0]],np.uint8)
        q=evaluar(a,b)
        self.assertEqual((q["TP"],q["FP"],q["FN"],q["TN"]),(1,1,1,1))
        self.assertAlmostEqual(q["dice"],.5);self.assertAlmostEqual(q["iou"],1/3)
        self.assertIsNone(evaluar(a*0,b*0)["dice"])

    def test_edicion_exportacion(self):
        im=np.zeros((SIDE,SIDE),np.uint8);orig,prep,g=preparar(png(im))
        auto=im.copy();auto[30:40,30:40]=1
        copia=mascara_editor(data_url(morfologia(auto,"Ampliar")*255))
        self.assertGreater(medidas(copia)["area"],medidas(auto)["area"])
        self.assertEqual(auto.sum(),100)
        r={"mascara":auto,"mapa":auto.astype(np.float32)}
        a=exportar(r,orig,prep,g,copia,auto,{"manual":True})
        with zipfile.ZipFile(BytesIO(a)) as z:
            a=np.array(Image.open(BytesIO(z.read("automatica/mascara_454.png"))))
            b=np.array(Image.open(BytesIO(z.read("revision_manual/mascara_454.png"))))
            self.assertEqual((a>0).sum(),100);self.assertGreater((b>0).sum(),100)
            self.assertTrue(json.loads(z.read("registro.json"))["manual"])

    def test_regla_morfologica(self):
        a=np.zeros((SIDE,SIDE),np.uint8);a[30:40,30:40]=1;a[42,42]=1
        self.assertEqual(medidas(a)["regiones"],2)
        self.assertEqual(morfologia(a,"Quitar regiones pequeñas",5,12).sum(),100)
        self.assertLess(morfologia(a,"Reducir").sum(),a.sum())

    def test_archivo_invalido(self):
        with self.assertRaises(ValueError):preparar(b"invalid")
        with self.assertRaises(ValueError):mascara_editor("no png")
if __name__=="__main__": unittest.main(verbosity=2)
