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
  const document={getElementById:id=>{assert.ok(nodes.has(id),id);return nodes.get(id);},createElement:tag=>new Element(tag),createTextNode:text=>Object.assign(new Element('#text'),{_text:String(text)}),visibilityState:'visible'};
  const requests=[],intervals=[];let active=settings.active,toolReady=!settings.toolPending;
  const context={document,location:{protocol:settings.real?'http:':'file:',search:''},URLSearchParams,structuredClone,console,
    setInterval:fn=>intervals.push(fn),fetch:async(target,options={})=>{
      if(!settings.real)throw Error('network forbidden');
      const url=new URL(target,'http://127.0.0.1:8787'),p=Object.fromEntries(url.searchParams);requests.push({route:url.pathname,...p,method:options.method||'GET',body:options.body,headers:options.headers});
      const data=context.RUN_DEMO,t=p.thread_id,c=data.calls[p.call_id];let result;
      if(settings.respond){const answer=await settings.respond(url.pathname,p,data);if(answer!==undefined)return {ok:true,json:async()=>structuredClone(answer)};}
      if(url.pathname==='/api/info')result={demo:false,services:{agent:{pid:4101,alive:!!active}},active_task:typeof active==='function'?active(data):active||null,...settings.control};
      else if(url.pathname.startsWith('/api/control/')){if(settings.command)return settings.command(url.pathname,options);result={phase:'starting',run_busy:true,stop_busy:false};}
      else if(url.pathname==='/api/tasks')result={items:data.tasks,next_offset:null};
      else if(url.pathname==='/api/task')result={counts:{model_call_started:2},coverage:'observed'};
      else if(url.pathname==='/api/records'){
        const all=Object.values(data.calls).filter(c=>c.thread_id===t).map((c,index)=>({call_id:c.call_id,event_id:c.call_id,sequence:index+1,stage:c.start.stage,created_at:new Date(Date.parse('2026-12-06T01:00:00Z')+index*1000).toISOString()}));
        const remaining=all.filter(c=>c.sequence>Number(p.after||0)),items=remaining.slice(0,settings.pageSize||100),after=items.at(-1)?.sequence||Number(p.after||0);
        result={items,after,next_after:items.length<remaining.length?after:null};
      }
      else if(url.pathname==='/api/call')result=c;
      else if(url.pathname==='/api/calls')result={items:Object.values(data.calls).filter(c=>c.thread_id===t).map(c=>c.start),next_after:null};
      else if(url.pathname==='/api/raw'){
        const payload=p.part==='request'?{model:'fixture-wire-model',messages:c.messages.map(m=>({role:m.role==='human'?'user':m.role,content:m.fullText||m.text})),tools:data.tools,fixture_wire_only:'original-value'}:{choices:[{message:{role:'assistant',content:c.publicText===undefined?'Synthetic public model response':c.publicText,tool_calls:c.parsedCalls||[]},finish_reason:c.finish?.finish_reason||'stop'}]};
        const text=JSON.stringify(payload,null,2),offset=Number(p.offset)||0,size=settings.chunkSize||20000;
        result={source:settings.legacy?'legacy_projection':'http_json',state:p.part==='response'&&!c.finish?'pending':'captured',attempts:[1],text:p.part==='response'&&!c.finish?'':text.slice(offset,offset+size),next_offset:p.part==='response'&&!c.finish?null:offset+size<text.length?offset+size:null};
      }
      else if(url.pathname==='/api/call-tools')result={items:p.call_id==='demo-call-before'?[{index:0,tool_call_id:'fixture-tool-1',name:'fixture_lookup',args:{value:1},result:{available:toolReady,state:'success'}}]:[],next_offset:null,state:c.finish?'recorded':'pending'};
      else if(url.pathname==='/api/raw-tool')result={available:toolReady,text:'{"record_id":"SAMPLE-017","value":"available"}',next_offset:null};
      else result={text:'synthetic fixture',next_offset:null};
      return {ok:true,json:async()=>structuredClone(result)};
    }};context.window=context;
  vm.createContext(context);
  for(const name of ['model.js','demo.js','records.js','app.js']){if(name==='app.js'&&settings.prepare)settings.prepare(context.RUN_DEMO);const source=fs.readFileSync(path.join(root,name),'utf8');assert.ok(!source.includes('.innerHTML'));vm.runInContext(source,context,{filename:name});}
  await flush();
  return {context,nodes,get:id=>nodes.get(id),requests,setActive:value=>{active=value;},setToolReady:value=>{toolReady=value;},tick:async()=>{for(const fn of intervals)await fn();await flush();}};
}
async function flush(){await new Promise(resolve=>setImmediate(resolve));await new Promise(resolve=>setImmediate(resolve));}
const active=data=>({thread_id:data.tasks[0].thread_id,run_id:'fixture-live'});

 test('demo has a single chronological feed with three fully expanded sections per call',async()=>{
  const h=await harness(),records=h.get('record-feed').children;
  assert.equal(records.length,2);assert.ok(!h.nodes.has('timeline'));assert.ok(!h.nodes.has('detail'));
  for(const record of records){assert.equal(record.children.filter(n=>n.className==='raw-section').length,3);assert.ok(!record.all().some(n=>n.tagName==='DETAILS'));}
  assert.ok(records[0].textContent.includes('准备读取合成记录'));assert.ok(records[1].textContent.includes('合成记录的公开响应'));
 });
 test('wire JSON is shown literally including tools and duplicate historical results',async()=>{
  const h=await harness({real:true,active}),text=h.get('record-feed').textContent;
  assert.match(text,/"fixture_wire_only": "original-value"/);assert.match(text,/"tools"/);assert.match(text,/"function"/);
  assert.match(text,/实际 HTTP JSON/);assert.match(text,/本次工具调用结果/);assert.match(text,/record_id/);
  assert.ok(text.indexOf('demo')<0||text.includes('Synthetic'));
  assert.ok(!h.get('record-feed').all().some(n=>n.tagName==='DETAILS'));
 });
 test('all record pages and long JSON bodies load automatically without preview truncation',async()=>{
  const h=await harness({real:true,active,pageSize:1,chunkSize:1000,prepare:data=>{data.calls['demo-call-after'].messages[0].fullText='Synthetic text '.repeat(2000)+'END_OF_FULL_REQUEST';}});
  assert.equal(h.get('record-feed').children.length,2);assert.match(h.get('record-feed').textContent,/END_OF_FULL_REQUEST/);
  assert.ok(h.requests.some(r=>r.route==='/api/records'&&r.after==='1'));assert.ok(h.requests.some(r=>r.route==='/api/raw'&&Number(r.offset)>20000));
 });
 test('legacy projections are labelled honestly and remain fully visible',async()=>{
  const h=await harness({real:true,active,legacy:true});assert.match(h.get('record-feed').textContent,/仅组装层记录，未采集原始 HTTP JSON/);assert.match(h.get('record-feed').textContent,/Synthetic public model response/);
 });
 test('completed records are retained while later calls append in order',async()=>{
  const h=await harness({real:true,active}),feed=h.get('record-feed'),first=feed.children[0];
  const next=structuredClone(h.context.RUN_DEMO.calls['demo-call-after']);next.call_id='fixture-next';next.start.call_id=next.call_id;next.publicText='NEXT_RESPONSE';h.context.RUN_DEMO.calls[next.call_id]=next;
  await h.tick();assert.equal(feed.children.length,3);assert.equal(feed.children[0],first);assert.match(feed.children[2].textContent,/NEXT_RESPONSE/);
 });
 test('pending tool results update without rebuilding the request or removing old tool history',async()=>{
  const h=await harness({real:true,active,toolPending:true}),record=h.get('record-feed').children[0],firstPre=record.all().find(n=>n.tagName==='PRE');
  assert.match(record.textContent,/仍有工具结果未记录/);h.setToolReady(true);await h.tick();
  assert.equal(record.all().find(n=>n.tagName==='PRE'),firstPre);assert.match(record.textContent,/available/);assert.match(record.textContent,/"tools"/);
 });
 test('scrolling up disables follow and polling preserves the reading position',async()=>{
  const h=await harness({real:true,active}),feed=h.get('record-feed');feed.scrollHeight=2000;feed.clientHeight=500;feed.scrollTop=120;await feed.listeners.scroll();await h.tick();
  assert.equal(feed.scrollTop,120);assert.equal(h.get('follow').checked,false);h.get('follow').checked=true;h.get('follow').listeners.change();assert.equal(feed.scrollTop,2000);
 });
 test('no running Agent causes no automatic history listing or body reads',async()=>{
  const h=await harness({real:true});assert.ok(h.requests.every(r=>r.route==='/api/info'));
  await h.get('history-tasks').click();assert.ok(h.requests.some(r=>r.route==='/api/tasks'));assert.ok(!h.requests.some(r=>r.route==='/api/records'));
 });
 test('manual history remains pinned and polling only updates status',async()=>{
  const h=await harness({real:true});await h.get('history-tasks').click();h.get('task-select').value='demo-run-baseline';await h.get('task-select').listeners.change();await flush();
  const before=h.requests.length;h.setActive(active);await h.tick();assert.ok(h.requests.slice(before).every(r=>r.route==='/api/info'));assert.equal(h.get('task-select').value,'demo-run-baseline');
 });
 test('automatic reads bind only to the exact active task and stop after it ends',async()=>{
  const h=await harness({real:true,active:data=>({thread_id:data.tasks[1].thread_id,run_id:'fixture-live'})});
  assert.ok(h.requests.filter(r=>r.thread_id).every(r=>r.thread_id==='demo-run-baseline'&&r.live_run_id==='fixture-live'));
  h.setActive(null);await h.tick();assert.equal(h.get('record-feed').children.length,1);assert.match(h.get('record-feed').textContent,/当前没有已确认运行/);
 });
 test('raw JSON uses text nodes and never inserts markup',async()=>{
  const h=await harness({real:true,active,prepare:data=>{data.calls['demo-call-after'].messages[0].fullText='<script>synthetic</script>';}});
  assert.match(h.get('record-feed').textContent,/<script>synthetic<\/script>/);assert.ok(!h.get('record-feed').all().some(n=>n.tagName==='SCRIPT'));
 });
 test('truncated and empty responses retain their explanatory states while raw JSON stays visible',async()=>{
  const h=await harness({real:true,active,prepare:data=>{const c=data.calls['demo-call-after'];c.finish.finish_reason='length';c.publicText='';}});
  assert.match(h.get('record-feed').textContent,/已达输出上限/);assert.match(h.get('record-feed').textContent,/输出达到上限/);assert.match(h.get('record-feed').textContent,/"content": ""/);
  const plain=await harness({real:true,active,prepare:data=>{data.calls['demo-call-after'].publicText='';}});assert.match(plain.get('record-feed').textContent,/空返回/);
 });
 test('invalid record cursors terminate loading with an explicit error',async()=>{
  const h=await harness({real:true,active,respond:route=>route==='/api/records'?{items:[],after:0,next_after:0}:undefined});assert.match(h.get('error').textContent,/记录分页位置无效/);
 });
 test('an unavailable input part does not suppress the returned JSON or recorded tool result',async()=>{
  const h=await harness({real:true,active,respond:(route,p)=>{if(route==='/api/raw'&&p.part==='request'&&p.call_id==='demo-call-before')throw Error('synthetic unreadable request');}});
  const first=h.get('record-feed').children[0];assert.match(first.textContent,/本部分未加载完整/);assert.match(first.textContent,/Synthetic public model response/);assert.match(first.textContent,/SAMPLE-017/);assert.match(first.textContent,/记录未加载完整/);
 });
 test('legacy return classifications for tools, invalid calls and restrictions are preserved',async()=>{
  const h=await harness(),M=h.context.ConsoleModel;
  const classify=(finish,content,calls=[])=>M.returnState({start:{},finish:{status:'succeeded',...finish}},{data:{content,tool_calls:calls}});
  assert.equal(classify({},'',[{id:'fixture',name:'fixture_lookup',args:{}}]).label,'已返回工具调用');
  assert.equal(classify({invalid_tool_call_count:1},'').label,'返回格式异常');
  assert.equal(classify({finish_reason:'content_filter'},'').label,'返回受限');
  assert.match(classify({finish_reason:'length'},'Partial public text').message,/返回正文可能不完整/);
 });
 test('comparison and reserved graph pages remain available',async()=>{
  const h=await harness();await h.get('compare-tab').click();await flush();assert.equal(h.get('compare-view').hidden,false);assert.match(h.get('compare-content').textContent,/demo-call-before/);
  await h.get('graph-tab').click();assert.equal(h.get('graph-view').hidden,false);assert.equal(h.get('compare-view').hidden,true);await h.get('observe-tab').click();assert.equal(h.get('observe-view').hidden,false);
 });
 test('demo lifecycle actions stay disabled and Hint is not available',async()=>{
  const h=await harness();for(const id of ['start-agent','end-agent','stop-all','run-hint'])assert.equal(h.get(id).disabled,true);assert.equal(h.requests.length,0);
 });
 test('start submits only target and tip, and duplicate submission is blocked',async()=>{
  let release;const h=await harness({real:true,control:{control_token:'fixture-token',control:{phase:'idle'}},command:()=>new Promise(resolve=>{release=()=>resolve({ok:true,json:async()=>({phase:'starting',run_busy:true})});})});
  h.get('run-target').value='fixture';h.get('run-tip').value='';h.get('run-hint').value='not submitted';const first=h.get('run-form').listeners.submit({preventDefault(){}});await h.get('run-form').listeners.submit({preventDefault(){}});
  const writes=h.requests.filter(r=>r.method==='POST');assert.equal(writes.length,1);assert.deepEqual(JSON.parse(writes[0].body),{target:'fixture',tip:''});assert.equal(writes[0].headers['X-Console-Token'],'fixture-token');release();await first;
 });
 test('the two stop actions remain distinct and errors do not cause retries',async()=>{
  const h=await harness({real:true,control:{control_token:'fixture-token',control:{phase:'running',run_busy:true}}});await h.get('end-agent').click();await h.get('stop-all').click();assert.deepEqual(h.requests.filter(r=>r.method==='POST').map(r=>r.route),['/api/control/end-agent','/api/control/stop-all']);
  const bad=await harness({real:true,control:{control_token:'fixture-token',control:{phase:'idle'}},command:async()=>({ok:false,status:409})});bad.get('run-target').value='fixture';await bad.get('run-form').listeners.submit({preventDefault(){}});await bad.tick();assert.equal(bad.requests.filter(r=>r.method==='POST').length,1);assert.match(bad.get('error').textContent,/正在进行/);
 });
 test('return classifier never infers a confirmed limit just from output usage',async()=>{
  const h=await harness(),M=h.context.ConsoleModel,state=M.returnState({start:{max_output:4096},finish:{status:'succeeded',usage:{output_tokens:4096}}},{data:{content:'',tool_calls:[]}});
  assert.equal(state.label,'空返回');assert.match(state.message,/记录不足以确认是否截断/);assert.equal(M.hasBody([]),false);assert.equal(M.hasBody([{type:'text',text:'Public'}]),true);
 });
