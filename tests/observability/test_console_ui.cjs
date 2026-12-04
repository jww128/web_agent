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
  replaceChildren(...items){this.children=[];this._text='';this.scrollTop=0;if(this.tagName==='SELECT')this._value='';this.append(...items);}
  setAttribute(key,value){this.attributes[key]=String(value);if(key==='class')this.className=String(value);}
  addEventListener(name,fn){this.listeners[name]=fn;}
  querySelector(selector){return this.all().find(n=>selector.startsWith('.')?n.className.split(' ').includes(selector.slice(1)):n.tagName===selector.toUpperCase())||null;}
  all(){return this.children.flatMap(n=>[n,...n.all()]);}
  remove(){if(this.parentElement)this.parentElement.children=this.parentElement.children.filter(n=>n!==this);}
  async click(){await this.listeners.click?.();}
}

async function harness(settings={}){
  const html=fs.readFileSync(path.join(root,'index.html'),'utf8'),nodes=new Map();
  for(const match of html.matchAll(/<(\w+)\b([^>]*\bid="([^"]+)"[^>]*)>/g)){const n=new Element(match[1]);n.hidden=/\bhidden\b/.test(match[2]);n.checked=/\bchecked\b/.test(match[2]);nodes.set(match[3],n);}
  const document={getElementById:id=>{assert.ok(nodes.has(id),id);return nodes.get(id);},createElement:tag=>new Element(tag),createTextNode:text=>Object.assign(new Element('#text'),{_text:String(text)}),createElementNS:(ns,tag)=>Object.assign(new Element(tag),{namespaceURI:ns}),visibilityState:'visible'};
  const requests=[],intervals=[],extraEvents=[];let active=settings.active;
  const context={document,location:{protocol:settings.real?'http:':'file:',search:''},URLSearchParams,structuredClone,console,
    setInterval:fn=>intervals.push(fn),fetch:async (target,options={})=>{
      if(!settings.real)throw Error('network forbidden');
      const url=new URL(target,'http://127.0.0.1:8787'),p=Object.fromEntries(url.searchParams);requests.push({route:url.pathname,...p,method:options.method||'GET',body:options.body,headers:options.headers});
      const data=context.RUN_DEMO,t=p.thread_id,c=data.calls[p.call_id];let result;
      if(url.pathname==='/api/info')result={demo:false,services:{agent:{pid:4101,alive:!!active}},active_task:typeof active==='function'?active(data):active||null,...settings.control};
      else if(url.pathname.startsWith('/api/control/')){if(settings.command)return settings.command(url.pathname,options);result={phase:'starting',run_busy:true,stop_busy:false};}
      else if(url.pathname==='/api/tasks')result={items:data.tasks,next_offset:null};
      else if(url.pathname==='/api/task')result={graph:data.graph,counts:{},coverage:'observed'};
      else if(url.pathname==='/api/timeline'){const events=[...data.timeline(t),...extraEvents];result={items:events.slice(Number(p.cursor)||0),cursor:String(events.length),has_more:false};}
      else if(url.pathname==='/api/calls')result={items:Object.values(data.calls).filter(c=>c.thread_id===t).map(c=>c.start),next_after:null};
      else if(url.pathname==='/api/call')result=c;
      else result={text:'synthetic fixture',next_offset:null};
      return {ok:true,json:async()=>structuredClone(result)};
    }};context.window=context;
  vm.createContext(context);
  for(const name of ['model.js','demo.js','app.js']){const source=fs.readFileSync(path.join(root,name),'utf8');assert.ok(!source.includes('.innerHTML'),name+' must render record content as text');vm.runInContext(source,context,{filename:name});}
  await flush();
  return {context,nodes,get:id=>nodes.get(id),requests,setActive:value=>{active=value;},addEvent:value=>extraEvents.push(value),tick:async()=>{for(const fn of intervals)await fn();await flush();}};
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

test('demo keeps lifecycle controls and hint disabled',async()=>{
  const h=await harness();
  for(const id of ['start-agent','end-agent','stop-all','run-hint'])assert.equal(h.get(id).disabled,true,id);
  await h.get('run-form').listeners.submit({preventDefault(){}});
  assert.equal(h.requests.length,0);
});

test('page start submits only target and tip with a control token and prevents duplicate submission',async()=>{
  let release;
  const h=await harness({real:true,control:{control_token:'fixture-token',control:{phase:'idle',run_busy:false,stop_busy:false}},
    command:()=>new Promise(resolve=>{release=()=>resolve({ok:true,json:async()=>({phase:'starting',run_busy:true,stop_busy:false})});})});
  assert.equal(h.get('start-agent').disabled,false);
  h.get('run-target').value='fixture-target';h.get('run-tip').value='';h.get('run-hint').value='must not submit';
  const first=h.get('run-form').listeners.submit({preventDefault(){}});
  await h.get('run-form').listeners.submit({preventDefault(){}});
  assert.equal(h.get('start-agent').disabled,true);
  const writes=h.requests.filter(r=>r.method==='POST');assert.equal(writes.length,1);
  assert.deepEqual(JSON.parse(writes[0].body),{target:'fixture-target',tip:''});
  assert.equal(writes[0].headers['X-Console-Token'],'fixture-token');
  assert.equal(writes[0].route,'/api/control/start');
  release();await first;
  assert.ok(!h.requests.some(r=>r.route==='/api/tasks'),'start must not enumerate old tasks');
});

test('two stop buttons submit distinct actions and starting state still permits stop',async()=>{
  const h=await harness({real:true,control:{control_token:'fixture-token',control:{phase:'starting',run_busy:true,stop_busy:false}}});
  assert.equal(h.get('start-agent').disabled,true);
  assert.equal(h.get('end-agent').disabled,false);
  await h.get('end-agent').click();await h.get('stop-all').click();
  assert.deepEqual(h.requests.filter(r=>r.method==='POST').map(r=>r.route),['/api/control/end-agent','/api/control/stop-all']);
  assert.equal(h.get('run-hint').disabled,true);
});

test('control errors are visible and requests are never retried automatically',async()=>{
  const h=await harness({real:true,control:{control_token:'fixture-token',control:{phase:'idle'}},command:async()=>({ok:false,status:409})});
  h.get('run-target').value='fixture';await h.get('run-form').listeners.submit({preventDefault(){}});
  assert.match(h.get('error').textContent,/正在进行/);await h.tick();
  assert.equal(h.requests.filter(r=>r.method==='POST').length,1);
});

test('polling preserves an operator scroll position and keeps reading live events',async()=>{
  const h=await harness({real:true,active:data=>({thread_id:data.tasks[0].thread_id,run_id:'fixture-live'})});
  const list=h.get('timeline');list.scrollHeight=1000;list.clientHeight=300;list.scrollTop=120;
  await list.listeners.scroll?.();
  const before=h.requests.filter(r=>r.route==='/api/timeline').length;
  await h.tick();
  assert.equal(list.scrollTop,120,'polling must not pull the operator back to the bottom');
  assert.ok(h.requests.filter(r=>r.route==='/api/timeline').length>before,'scroll-follow must not disable live data polling');
  assert.equal(h.get('follow').checked,false);
  h.addEvent({id:'fixture-new',kind:'node_started',node_execution_id:'node-new',created_at:'2026-12-04T10:00:00Z',metadata:{node:'new_fixture'}});
  await h.tick();assert.equal(list.scrollTop,120,'a DOM rebuild for new records must preserve the viewport');
  assert.match(list.textContent,/new_fixture/);
});

test('startup with no running Agent reads no task history until explicitly selected',async()=>{
  const h=await harness({real:true,active:null});
  assert.deepEqual(h.requests.filter(r=>r.route!=='/api/info'),[],'default startup must not enumerate or read historical records');
  await h.get('history-tasks').click();await flush();
  assert.ok(h.requests.some(r=>r.route==='/api/tasks'));
  assert.ok(!h.requests.some(r=>r.route==='/api/task'));
  h.get('task-select').value='demo-run-baseline';await h.get('task-select').listeners.change();await flush();
  assert.ok(h.requests.some(r=>r.route==='/api/task'&&r.thread_id==='demo-run-baseline'));
  const before=h.requests.length;await h.tick();
  assert.ok(h.requests.slice(before).every(r=>r.route==='/api/info'),'manual historical view must not auto-poll task data');
});

test('automatic view uses the exact running task rather than the newest historical entry',async()=>{
  const h=await harness({real:true,active:data=>({thread_id:data.tasks[1].thread_id,run_id:'fixture-live'})});
  const reads=h.requests.filter(r=>['/api/task','/api/timeline','/api/call'].includes(r.route));
  assert.ok(reads.length>0);assert.ok(reads.every(r=>r.thread_id==='demo-run-baseline'));
  assert.ok(!h.requests.some(r=>r.route==='/api/tasks'));
  h.setActive(null);const before=h.requests.length;await h.tick();
  assert.ok(h.requests.slice(before).every(r=>r.route==='/api/info'),'finished task must stop auto-reading immediately');
  assert.match(h.get('timeline').textContent,/等待当前运行任务/);
});

test('re-enabling follow explicitly returns to the bottom',async()=>{
  const h=await harness(),list=h.get('timeline');
  list.scrollHeight=1000;list.clientHeight=300;list.scrollTop=120;
  list.listeners.scroll();assert.equal(h.get('follow').checked,false);
  h.get('follow').checked=true;h.get('follow').listeners.change();
  assert.equal(list.scrollTop,1000);
});

test('a manually selected task stays pinned when the running Agent changes',async()=>{
  const h=await harness({real:true,active:data=>({thread_id:data.tasks[0].thread_id,run_id:'fixture-live'})});
  await h.get('history-tasks').click();
  h.get('task-select').value='demo-run-baseline';await h.get('task-select').listeners.change();await flush();
  const before=h.requests.length;
  h.setActive({thread_id:'fixture-new-agent-task',run_id:'fixture-new-run'});await h.tick();
  assert.ok(h.requests.slice(before).every(r=>r.route==='/api/info'));
  assert.equal(h.get('task-select').value,'demo-run-baseline');
});
