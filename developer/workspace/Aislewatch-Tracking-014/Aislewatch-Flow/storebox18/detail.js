// Local advisory on a displayed preview. No fetch, recording or stored pixels.
function inspectPixels(bytes,width,height){
  if(!Number.isInteger(width)||!Number.isInteger(height)||width<1||height<1||
     bytes.length!==width*height*4) throw Error('Invalid preview');
  let dark=0,white=0,edges=0;
  const line=new Uint8Array(width);
  for(let y=0,k=0;y<height;y++){
    let left=0;
    for(let x=0;x<width;x++,k+=4){
      const luma=(54*bytes[k]+183*bytes[k+1]+19*bytes[k+2])>>8;
      if(luma<28)dark++;
      if(luma>232)white++;
      if((x&&Math.abs(luma-left)>32)||(y&&Math.abs(luma-line[x])>32))edges++;
      line[x]=left=luma;
    }
  }
  const n=width*height;
  if(dark>.65*n) return 'Very dark. Check lighting or move the selection away from a black border.';
  if(white>.65*n) return 'Very bright. Check glare and confirm package edges are visible.';
  if(edges<.01*n) return 'Little edge detail. Check focus or compare the main stream.';
  return 'Check that two adjacent products stay distinguishable when a hand moves between them.';
}

function detailPanel(field,preview){
  const canvas=field('shelfDetail'),note=field('detailNote'),panel=field('detailPanel');
  const ctx=canvas.getContext('2d',{willReadFrequently:true});
  let crop=[0,0,1,1];
  function hide(){
    canvas.width=canvas.height=1;
    panel.hidden=true;
    note.textContent='';
  }
  function render(box){
    crop=box;
    hide();
    if(preview.hidden||!preview.complete||!preview.naturalWidth||
       (box[2]===1&&box[3]===1)||box[2]<.05||box[3]<.05)return;
    const W=preview.naturalWidth,H=preview.naturalHeight;
    const [x,y,w,h]=box.map((v,i)=>Math.round(v*(i%2?H:W)));
    canvas.width=Math.min(w,W-x);
    canvas.height=Math.min(h,H-y);
    if(!ctx||!canvas.width||!canvas.height)return;
    const a=canvas.width,b=canvas.height;
    ctx.drawImage(preview,x,y,a,b,0,0,a,b);
    note.textContent='Selected preview area · '+a+' × '+b+' px. '+
        inspectPixels(ctx.getImageData(0,0,a,b).data,a,b);
    panel.hidden=false;
  }
  preview.addEventListener('load',()=>render(crop));
  return render;
}

function profileHelp(field){
  const kind=field('kind').value,el=field('qualityAdvice');
  const explanation='The activity preview uses 640 × 360 at 5 fps. It cannot confirm item tracking.';
  let msg='Use Test video and draw a shelf area to inspect detail.';
  if(kind==='onvif'){
    const opt=field('profile').selectedOptions[0];
    msg=opt?.dataset?.encoder||'Find profiles to compare settings reported by the recorder.';
  }else if(['hikvision','dahua','reolink'].includes(kind)){
    msg=field('stream').value==='sub'?
      'Substream uses less capacity. If packages blur together, test the main stream on this channel.':
      'Main stream selected. Compare the same shelf and check recorder load.';
  }
  el.textContent=msg+' '+explanation;
}
