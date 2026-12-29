// Private offline projection. The caller supplies a synchronous generated-page reader.
// No browser storage, request handler, review action, video, names or source fields.
function mountBacklog(root,read){
  const doc=root.ownerDocument;
  let tab='pending',next=null;
  function node(parent,tag,text){
    const element=doc.createElement(tag);
    if(text!==undefined)element.textContent=text;
    parent.appendChild(element);
    return element;
  }
  function button(parent,text,fn){
    const b=node(parent,'button',text);
    b.type='button';
    b.onclick=fn;
    return b;
  }
  function show(cursor){
    root.replaceChildren();
    next=null;
    const titles={pending:'Pending',unplaced:'Unplaced',reviewed:'Reviewed',all:'All'};
    const labels={pending:'Awaiting decision',flagged:'Follow-up requested',
                  uncertain:'Decision uncertain',dismissed:'Dismissed'};
    try{
      const result=read(tab,cursor);
      const c=result.counts;
      if(result.tab!==tab||!Array.isArray(result.rows)||result.rows.length>100||
         !Object.keys(titles).every(k=>Number.isSafeInteger(c[k])&&c[k]>=0)||
         c.all!==c.pending+c.reviewed||c.unplaced>c.all||c[tab]<result.rows.length||
         typeof result.refresh_needed!=='boolean'||
         !(result.next===null||/^[0-9a-f]{32}$/.test(result.next))||
         result.rows.some(item=>!Object.hasOwn(labels,item.status)||typeof item.unplaced!=='boolean'))
         throw Error('Unexpected page');
      const nav=node(root,'nav');
      for(const [k,label] of Object.entries(titles)){
        const b=button(nav,label+' ('+c[k]+')',()=>{tab=k;show(null)});
        b.setAttribute('aria-pressed',String(tab===k));
      }
      const status=node(root,'p');
      status.setAttribute('role','status');
      status.textContent=result.refresh_needed?'Records changed. Refresh to see current results.':
        c[tab]===0?'No eligible records in this queue.':
        result.rows.length?'Showing '+result.rows.length+(result.rows.length===1?' record. ':' records. ')+c[tab]+' eligible in total.':
        'No more records on this page. Refresh to return to the beginning.';
      const list=node(root,'ol');
      for(const item of result.rows){
        node(list,'li',labels[item.status]+(item.unplaced?' · Check placement':''));
      }
      next=result.next;
      if(next!==null)button(root,'Older records',()=>show(next));
    }catch{
      root.replaceChildren();
      node(root,'p','Queue unavailable. Refresh before continuing.').setAttribute('role','status');
    }
    button(root,'Refresh',()=>show(null));
  }
  show(null);
}
if(typeof module!=='undefined')module.exports={mountBacklog};
