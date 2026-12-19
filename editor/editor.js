export default function(component){
  const {parentElement,data,setTriggerValue}=component;
  const root=parentElement.querySelector('.studio');
  if(!root||!data)return;
  if(root._controller && root._controller.revision===data.revision){
    root._controller.send=setTriggerValue;
    return;
  }
  const ctrl={revision:data.revision,send:setTriggerValue};root._controller=ctrl;
  const W=454, canvas=root.querySelector('canvas'), view=canvas.getContext('2d');
  const mask=document.createElement('canvas');mask.width=mask.height=W;
  const ctx=mask.getContext('2d',{willReadFrequently:true});
  const tint=document.createElement('canvas');tint.width=tint.height=W;
  const tctx=tint.getContext('2d');
  let original=null, initial=null, history=[], index=-1, points=[], last=null, dragVertex=-1, dragging=false,
      roi=null, roiStart=null, ruler=[], logs=[], ready=false, dirty=false;
  const $=s=>root.querySelector(s), tool=()=>$('.tool').value, status=t=>$('.status').textContent=t;
  const getImage=src=>new Promise((ok,no)=>{const im=new Image();im.onload=()=>ok(im);im.onerror=no;im.src=src;});
  const loc=e=>{let b=canvas.getBoundingClientRect();return [Math.max(0,Math.min(W-1,(e.clientX-b.left)*W/b.width)),Math.max(0,Math.min(W-1,(e.clientY-b.top)*W/b.height))];};
  const dist=(a,b)=>Math.hypot(a[0]-b[0],a[1]-b[1]);
  function redraw(){
    if(!ready)return;
    view.clearRect(0,0,W,W);view.drawImage(original,0,0,W,W);
    const src=ctx.getImageData(0,0,W,W).data, td=tctx.createImageData(W,W);
    const a=Math.round(Number($('.opacity').value)*2.55);
    for(let i=0;i<src.length;i+=4){if(src[i]>=128){td.data[i]=20;td.data[i+1]=218;td.data[i+2]=195;td.data[i+3]=a;}}
    tctx.putImageData(td,0,0);view.drawImage(tint,0,0);
    if(points.length){
      view.strokeStyle=tool()==='subpoly'?'#fc7d67':'#fbd65d';view.lineWidth=2;view.setLineDash([5,3]);view.beginPath();
      points.forEach((p,i)=>i?view.lineTo(...p):view.moveTo(...p));view.stroke();view.setLineDash([]);
      for(const p of points){view.fillStyle='#fff3bd';view.beginPath();view.arc(p[0],p[1],4,0,Math.PI*2);view.fill();view.strokeStyle='#172734';view.stroke();}
    }
    if(roi){view.strokeStyle='#ffdc55';view.setLineDash([5,4]);view.lineWidth=2;view.strokeRect(roi[0],roi[1],roi[2],roi[3]);view.setLineDash([]);}
    if(ruler.length){
      view.strokeStyle='#f9db62';view.fillStyle='#f9db62';view.lineWidth=2;view.beginPath();view.moveTo(...ruler[0]);if(ruler[1])view.lineTo(...ruler[1]);view.stroke();
      for(const p of ruler){view.beginPath();view.arc(p[0],p[1],3,0,Math.PI*2);view.fill();}
    }
    $('.close-poly').disabled=points.length<3;
    $('.crop').disabled=!roi||roi[2]<1||roi[3]<1;
    $('.undo').disabled=index<=0;$('.redo').disabled=index>=history.length-1;
    $('.save').disabled=!dirty||points.length>0||!ready;
  }
  function push(label){
    history=history.slice(0,index+1);history.push(ctx.getImageData(0,0,W,W));
    if(history.length>25)history.shift();
    index=history.length-1;dirty=true;logs.push(label);logs=logs.slice(-50);status(label+' · pendiente de aplicar');redraw();
  }
  function stroke(a,b){
    ctx.strokeStyle=ctx.fillStyle=tool()==='erase'?'black':'white';ctx.lineWidth=Number($('.brush').value);ctx.lineCap='round';ctx.lineJoin='round';
    ctx.beginPath();ctx.moveTo(...a);ctx.lineTo(...b);ctx.stroke();
    if(dist(a,b)<.01){ctx.beginPath();ctx.arc(a[0],a[1],ctx.lineWidth/2,0,Math.PI*2);ctx.fill();}
  }
  function polygon(){
    if(points.length<3)return;
    ctx.fillStyle=tool()==='subpoly'?'black':'white';ctx.beginPath();
    points.forEach((p,i)=>i?ctx.lineTo(...p):ctx.moveTo(...p));ctx.closePath();ctx.fill();
    points=[];push(tool()==='subpoly'?'Polígono retirado':'Polígono añadido');
  }
  $('.close-poly').onclick=polygon;
  $('.cancel').onclick=()=>{points=[];roi=null;ruler=[];redraw();status('Trazado cancelado');};
  $('.crop').onclick=()=>{if(!roi)return;let [x,y,w,h]=roi;ctx.fillStyle='black';ctx.fillRect(0,0,W,y);ctx.fillRect(0,y,x,h);ctx.fillRect(x+w,y,W-x-w,h);ctx.fillRect(0,y+h,W,W-y-h);roi=null;push('Recorte a zona de interés');};
  $('.undo').onclick=()=>{if(index>0){ctx.putImageData(history[--index],0,0);dirty=true;logs.push('Deshacer');redraw();status('Cambio deshecho · pendiente de aplicar');}};
  $('.redo').onclick=()=>{if(index<history.length-1){ctx.putImageData(history[++index],0,0);dirty=true;logs.push('Rehacer');redraw();status('Cambio rehecho · pendiente de aplicar');}};
  $('.reset').onclick=()=>{if(!ready)return;ctx.putImageData(initial,0,0);points=[];roi=null;ruler=[];push('Base restaurada');};
  $('.tool').onchange=()=>{points=[];roi=null;ruler=[];redraw();status('Herramienta seleccionada');};
  for(const name of ['brush','opacity','zoom'])$('.'+name).oninput=()=>{
    const val=$('.'+name).value;$('.'+name+'-val').textContent=val+(name==='brush'?' px':' %');
    if(name==='zoom'){canvas.style.width=(val==='100'?'min(100%, 580px)':(Number(val)*5.8)+'px');$('.viewport').style.justifyContent=val==='100'?'center':'flex-start';}
    redraw();
  };
  canvas.onpointerdown=e=>{
    if(!ready||e.button!==0)return; e.preventDefault();const p=loc(e), t=tool();canvas.setPointerCapture(e.pointerId);
    if(t==='addpoly'||t==='subpoly'){
      const k=points.findIndex(v=>dist(v,p)<9);
      if(k>=0){dragVertex=k;dragging=true;}
      else{points.push(p);status(points.length+' vértices · cierra el polígono al terminar');}
    }else if(t==='brush'||t==='erase'){dragging=true;last=p;stroke(p,p);}
    else if(t==='roi'){roiStart=p;roi=[p[0],p[1],0,0];dragging=true;}
    else if(t==='ruler'){if(ruler.length===1){ruler.push(p);let dx=(p[0]-ruler[0][0])*data.sx,dy=(p[1]-ruler[0][1])*data.sy;status('Distancia aproximada en cuadrícula original: '+Math.hypot(dx,dy).toFixed(1)+' px');}
      else{ruler=[p];status('Marca el segundo punto');}}
    redraw();
  };
  canvas.onpointermove=e=>{
    if(!ready||!dragging)return;const p=loc(e),t=tool();
    if(dragVertex>=0){points[dragVertex]=p;}
    else if(t==='brush'||t==='erase'){stroke(last,p);last=p;}
    else if(t==='roi'&&roiStart){roi=[Math.min(roiStart[0],p[0]),Math.min(roiStart[1],p[1]),Math.abs(p[0]-roiStart[0]),Math.abs(p[1]-roiStart[1])];}
    redraw();
  };
  function end(e){if(!dragging)return;const t=tool();dragging=false;dragVertex=-1;last=null;roiStart=null;
    if(t==='brush'||t==='erase')push(t==='erase'?'Borrador aplicado':'Pincel aplicado');else redraw();}
  canvas.onpointerup=end;canvas.onpointercancel=end;
  $('.save').onclick=()=>{
    if(!ready||!dirty||points.length)return;
    const pix=ctx.getImageData(0,0,W,W);
    for(let i=0;i<pix.data.length;i+=4){const v=pix.data[i]>=128?255:0;pix.data[i]=pix.data[i+1]=pix.data[i+2]=v;pix.data[i+3]=255;}
    ctx.putImageData(pix,0,0);
    status('Enviando edición…');$('.save').disabled=true;
    ctrl.send('commit',{revision:data.revision,mask:mask.toDataURL('image/png'),operaciones:logs.slice(-50)});
  };
  Promise.all([getImage(data.image),getImage(data.mask)]).then(([im,m])=>{
    if(root._controller!==ctrl)return;original=im;ctx.drawImage(m,0,0,W,W);initial=ctx.getImageData(0,0,W,W);history=[initial];index=0;ready=true;
    status('Editor listo · máscara de trabajo en verde');redraw();
  }).catch(()=>status('No se pudieron cargar las imágenes del editor.'));
}
