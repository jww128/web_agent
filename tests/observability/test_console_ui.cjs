// Synthetic DOM smoke checks. No browser, socket, subprocess or dependencies.
const {test}=require('node:test');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const path=require('node:path');
const vm=require('node:vm');
const root=path.resolve(__dirname,'../../app/viewer/static');

class Element {
  constructor(tag='div'){this.tagName=tag.toUpperCase();this.children=[];this.attributes={};this.style={};this.listeners={};this.className='';this._text='';this._value='';this.hidden=false;this.checked=false;this.scrollTop=0;this.scrollHeight=100;const self=this;this.classList={add(name){if(!self.className.split(' ').includes(name))self.className+=' '+name;},remove(name){self.className=self.className.split(' ').filter(x=>x!==name).join(' ');}};}
  set textContent(value){this._text=String(value);this.children=[];}
  get textContent(){return this._text+this.children.map(n=>n.textContent).join('');}
  set value(value){this._value=String(value);}
  get value(){return this._value||(this.tagName==='SELECT'?this.children[0]?.value||'':'');}
  append(...items){for(const item of items){const n=typeof item==='string'?Object.assign(new Element('#text'),{_text:item}):item;n.parentElement=this;this.children.push(n);}}
  replaceChildren(...items){this.children=[];this._text='';if(this.tagName==='SELECT')this._value='';this.append(...items);}
  setAttribute(key,value){this.attributes[key]=String(value);if(key==='class')this.className=String(value);}
  addEventListener(name,fn){this.listeners[name]=fn;}
  querySelector(selector){return this.all().find(n=>selector.startsWith('.')?n.className.split(' ').includes(selector.slice(1)):n.tagName===selector.toUpperCase())||null;}
  all(){return this.children.flatMap(n=>[n,...n.all()]);}
  remove(){if(this.parentElement)this.parentElement.children=this.parentElement.children.filter(n=>n!==this);}
  async click(){await this.listeners.click?.();}
}

async function harness(){
  const html=fs.readFileSync(path.join(root,'index.html'),'utf8'),nodes=new Map();
  for(const match of html.matchAll(/<(\w+)\b([^>]*\bid="([^"]+)"[^>]*)>/g)){const n=new Element(match[1]);n.hidden=/\bhidden\b/.test(match[2]);n.checked=/\bchecked\b/.test(match[2]);nodes.set(match[3],n);}
  const document={getElementById:id=>{assert.ok(nodes.has(id),id);return nodes.get(id);},createElement:tag=>new Element(tag),createTextNode:text=>Object.assign(new Element('#text'),{_text:String(text)}),createElementNS:(ns,tag)=>Object.assign(new Element(tag),{namespaceURI:ns}),visibilityState:'visible'};
  const context={document,location:{protocol:'file:',search:''},URLSearchParams,structuredClone,console,setInterval:()=>1,fetch:()=>{throw Error('network forbidden');}};context.window=context;
  vm.createContext(context);
  for(const name of ['model.js','demo.js','app.js']){const source=fs.readFileSync(path.join(root,name),'utf8');assert.ok(!source.includes('.innerHTML'),name+' must render record content as text');vm.runInContext(source,context,{filename:name});}
  await flush();
  return {context,nodes,get:id=>nodes.get(id)};
}
async function flush(){await new Promise(resolve=>setImmediate(resolve));await new Promise(resolve=>setImmediate(resolve));}
function find(node,text){const found=node.all().find(n=>n.tagName==='BUTTON'&&n.textContent.includes(text));assert.ok(found,'button '+text);return found;}

test('demo loads without network and graph filters the actual execution timeline',async()=>{
  const h=await harness();assert.equal(h.get('services').children.length,3);
  assert.match(h.get('detail').textContent,/最终请求/);
  const before=h.get('timeline').children.length;
  const tool=h.get('graph').all().find(n=>n.tagName==='BUTTON'&&n.textContent.includes('tool'));
  await tool.click();assert.ok(h.get('timeline').children.length<before);
  assert.match(h.get('timeline').textContent,/工具结果/);
  await h.get('clear-node').click();assert.equal(h.get('timeline').children.length,before);
});

test('tool results, source manifest, response and full message inspect existing synthetic data',async()=>{
  const h=await harness();await find(h.get('timeline'),'工具结果').click();await flush();
  assert.match(h.get('detail').textContent,/SAMPLE-017/);assert.match(h.get('detail').textContent,/available/);
  await find(h.get('timeline'),'模型请求').click();await flush();
  await find(h.get('detail-tabs'),'组装来源').click();assert.match(h.get('detail').textContent,/上下文组装/);
  await find(h.get('detail-tabs'),'响应').click();await flush();assert.match(h.get('detail').textContent,/已确认 SAMPLE-017/);
  await find(h.get('detail-tabs'),'工具 schema').click();await flush();assert.match(h.get('detail').textContent,/fixture_lookup/);
  await find(h.get('detail-tabs'),'上下文').click();await find(h.get('detail'),'展开完整').click();await flush();
  assert.match(h.get('detail').textContent,/"type": "system"/);
});

test('comparison supports two calls and a second task',async()=>{
  const h=await harness();await h.get('compare-tab').click();await flush();
  assert.equal(h.get('observe-view').hidden,true);assert.match(h.get('compare-content').textContent,/demo-call-before/);assert.match(h.get('compare-content').textContent,/demo-call-after/);
  const selects=h.get('compare-controls').all().filter(n=>n.tagName==='SELECT');
  selects[2].value='demo-run-baseline';await selects[2].listeners.change();await flush();
  assert.match(h.get('compare-content').textContent,/demo-call-baseline/);
  await h.get('observe-tab').click();assert.equal(h.get('observe-view').hidden,false);
});

test('filtering and hashes distinguish hidden-tail differences and missing content',async()=>{
  const h=await harness(),M=h.context.ConsoleModel;
  const a={messages:[{role:'human',text:'same preview',content_hash:'first',state:'available'}]},b={messages:[{role:'human',text:'same preview',content_hash:'second',state:'available'}]};
  assert.equal(M.compare(a,b)[0].state,'different');b.messages[0].state='missing';assert.equal(M.compare(a,b)[0].state,'unknown');
  h.get('search').value='fixture_lookup';h.get('search').listeners.input();assert.match(h.get('timeline').textContent,/fixture_lookup/);
});

test('CSS has no external assets and HTML uses accessible local-only controls',()=>{
  const css=fs.readFileSync(path.join(root,'app.css'),'utf8'),html=fs.readFileSync(path.join(root,'index.html'),'utf8');
  assert.ok(!/url\(\s*["']?https?:|@import\s+["']https?:/.test(css));assert.ok(!/src="https?:/.test(html));
  assert.match(html,/aria-label="选择任务"/);assert.match(html,/role="alert"/);
});
