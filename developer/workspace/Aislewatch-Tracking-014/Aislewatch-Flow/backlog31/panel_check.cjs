// Isolated in-memory UI controls against generated server projections.
'use strict';
const assert=require('node:assert/strict');
const {mountBacklog}=require('./panel.js');
const fs=require('node:fs');
const {baseline,pages}=JSON.parse(fs.readFileSync(0,'utf8'));
// Read only pinned baseline selectors. Never interpret input data as executable text.
function pinned(name,digest){
  const contents=fs.readFileSync(require('node:path').join(__dirname,'..','web',name));
  assert.equal(require('node:crypto').createHash('sha256').update(contents).digest('hex').toUpperCase(),digest);
  return contents.toString('utf8');
}
const inbox=pinned('inbox.js','42D7D6C2B5BAF090A294D662CB63B6B5CF9D07B159812361690D38BB2AD18B98');
const main=pinned('main.js','FDFB3241A95F1A5B383823410C0DB20D97169E89EE83114F4C806EC9608A8CA1');
const primary=inbox.slice(inbox.indexOf('const primary='),inbox.indexOf('function destination('));
const summary=main.split(/\r?\n/).find(s=>s.includes('const count=s.db.events.filter'));
const old=Function('s',primary+'\n'+summary+'\nreturn [count,unplaced().length]')({db:{events:baseline}});
assert.deepEqual(old,[0,0]);
console.log('Original 1000-row slice. Pending '+old[0]+', unplaced '+old[1]+'.');
if(process.argv.includes('--baseline-only'))process.exit(0);

class FakeElement{
  constructor(tag){this.tag=tag;this.ownerDocument={createElement:tag=>new FakeElement(tag)};this.replaceChildren()}
  replaceChildren(){this.children=[];this.textContent=''}
  appendChild(child){this.children.push(child)}
  setAttribute(key,value){this[key]=value}
  descend(){return [this,...this.children.flatMap(c=>c.descend())]}
}
const root=new FakeElement('section');
const all=()=>root.descend().map(e=>e.textContent).join('|');
function click(text){
  const control=root.descend().find(item=>item.tag==='button'&&item.textContent===text);
  assert(control,text);
  control.onclick();
}
let fault=false;
mountBacklog(root,(tab,cursor)=>{
  if(fault)throw Error('forbidden fixture text');
  const page=pages[tab].find(r=>r.cursor===cursor);
  if(!page)throw Error('expired');
  return page.body;
});
assert.match(all(),/Pending \(1\).*Unplaced \(1\)/);
assert.match(all(),/Awaiting decision/);
click('Unplaced (1)');
assert.match(all(),/Dismissed · Check placement/);
click('Reviewed (1001)');
assert.match(all(),/Showing 2 records/);
click('Older records');
assert.match(all(),/Records changed/);
assert.doesNotMatch(all(),/private-fixture|[a-f0-9]{32}|Queue clear|forbidden fixture/);
fault=true;
click('Refresh');
assert.match(all(),/Queue unavailable/);
assert.doesNotMatch(all(),/private-fixture|[a-f0-9]{32}|Queue clear|forbidden fixture/);
fault=false;
click('Refresh');
assert.match(all(),/Showing 2 records/);
console.log('Private panel. Pending 1, unplaced 1. Dismissed pickup retained. Page, change, read failure and refresh controls passed.');
const base=pages.pending[0].body;
for(const change of [
  {rows:[{status:'private-fixture',unplaced:false}]},
  {rows:Array(101).fill(base.rows[0]),counts:{pending:101,all:101,reviewed:0,unplaced:0}},
  {counts:{pending:-1,all:1000,reviewed:1001,unplaced:1}},
  {tab:'reviewed'},{next:'private-fixture'},
]){
  mountBacklog(root,()=>({...base,...change}));
  assert.equal(all(),'|Queue unavailable. Refresh before continuing.|Refresh');
}
console.log('Private panel rejected five malformed projections without showing their contents.');
