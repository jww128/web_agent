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
      if(settings.respond){const response=await settings.respond(url.pathname,p,data);if(response!==undefined)return {ok:true,json:async()=>structuredClone(response)};}
      if(url.pathname==='/api/info')result={demo:false,services:{agent:{pid:4101,alive:!!active}},active_task:typeof active==='function'?active(data):active||null,...settings.control};
      else if(url.pathname.startsWith('/api/control/')){if(settings.command)return settings.command(url.pathname,options);result={phase:'starting',run_busy:true,stop_busy:false};}
      else if(url.pathname==='/api/tasks')result={items:data.tasks,next_offset:null};
      else if(url.pathname==='/api/task')result={graph:data.graph,counts:{},coverage:'observed'};
      else if(url.pathname==='/api/timeline'){const events=[...data.timeline(t),...extraEvents];result={items:events.slice(Number(p.cursor)||0),cursor:String(events.length),has_more:false};}
      else if(url.pathname==='/api/calls')result={items:Object.values(data.calls).filter(c=>c.thread_id===t).map(c=>c.start),next_after:null};
      else if(url.pathname==='/api/call'){const offset=Number(p.offset)||0;result={...c,messages:c.messages.slice(offset,offset+20),next_offset:offset+20<c.messages.length?offset+20:null};}
      else if(url.pathname==='/api/part'){
        const content=p.part==='message'?{type:c.messages[p.index].role,data:{content:c.messages[p.index].fullText||c.messages[p.index].text,additional_kwargs:{fixture_protocol:'must not display'}}}:p.part==='tools'?data.tools:{type:'ai',data:{content:'Synthetic public model response',tool_calls:[],response_metadata:{fixture_protocol:'must not display'}}};
        const text=JSON.stringify(content),offset=Number(p.offset)||0,size=settings.chunkSize||20000;result={text:text.slice(offset,offset+size),next_offset:offset+size<text.length?offset+size:null};
      }
      else if(url.pathname==='/api/call-tools')result={items:[],next_offset:null,state:'recorded'};
      else if(url.pathname==='/api/tool')result={name:'fixture_lookup',args:{value:1},text:'Synthetic tool result',next_offset:null,available:true,state:'success'};
      else if(url.pathname==='/api/source')result=!p.path?{items:[{path:'0',reference:{message_id:'fixture-original'}}],next_offset:null}:{state:'available',text:'Synthetic original source paragraph',next_offset:null,sources:[],next_sources_offset:null,reference:{message_id:'fixture-original'},role:'human'};
      else result={text:'synthetic fixture',next_offset:null};
      return {ok:true,json:async()=>structuredClone(result)};
    }};context.window=context;
  vm.createContext(context);
  for(const name of ['model.js','demo.js','detail.js','app.js']){if(name==='app.js'&&settings.prepare)settings.prepare(context.RUN_DEMO);const source=fs.readFileSync(path.join(root,name),'utf8');assert.ok(!source.includes('.innerHTML'),name+' must render record content as text');vm.runInContext(source,context,{filename:name});}
  await flush();
  return {context,nodes,get:id=>nodes.get(id),requests,setActive:value=>{active=value;},addEvent:value=>extraEvents.push(value),tick:async()=>{for(const fn of intervals)await fn();await flush();}};
}
async function flush(){await new Promise(resolve=>setImmediate(resolve));await new Promise(resolve=>setImmediate(resolve));}
function find(node,text){const found=node.all().find(n=>n.tagName==='BUTTON'&&n.textContent.includes(text));assert.ok(found,'button '+text);return found;}

test('home has only two timeline kinds, retains statistics and reserves a separate graph page',async()=>{
  const h=await harness();assert.equal(h.get('services').children.length,3);
  assert.match(h.get('detail').textContent,/完整上下文已加载/);
  assert.ok(!h.nodes.has('graph'));assert.equal(h.get('filters').children.length,3);
  assert.ok(!/节点开始|恢复点|上下文压缩|模型返回/.test(h.get('timeline').textContent));
  assert.match(h.get('metrics').textContent,/模型调用/);
  const before=h.get('timeline').children.length;
  await find(h.get('filters'),'工具调用').click();assert.equal(h.get('timeline').children.length,1);
  await find(h.get('filters'),'全部').click();assert.equal(h.get('timeline').children.length,before);
  await h.get('graph-tab').click();assert.equal(h.get('observe-view').hidden,true);assert.equal(h.get('graph-view').hidden,false);
  assert.match(h.get('graph-view').textContent||fs.readFileSync(path.join(root,'index.html'),'utf8'),/后续用于多任务/);
  await h.get('observe-tab').click();assert.equal(h.get('graph-view').hidden,true);
});

test('detail shows body, model response, tools, metrics and readable source without protocol JSON',async()=>{
  const h=await harness();await find(h.get('timeline'),'工具调用').click();await flush();
  assert.match(h.get('detail').textContent,/SAMPLE-017/);assert.match(h.get('detail').textContent,/available/);
  await find(h.get('timeline'),'上下文发送').click();await flush();
  const text=h.get('detail').textContent;
  for(const label of ['1 · 发送给模型','2 · 模型返回','3 · 本次工具调用与结果','4 · Token 与缓存'])assert.ok(text.includes(label));
  assert.match(text,/fixture_lookup/);assert.ok(!/\"type\":|additional_kwargs|response_metadata|input_count_method/.test(text));
  const entries=h.get('timeline').all().filter(n=>n.tagName==='BUTTON'&&n.textContent.includes('上下文发送'));
  await entries.at(-1).click();await flush();
  await find(h.get('detail'),'查看本次历史摘要的来源').click();await flush();
  await find(h.get('source-content'),'查看来源').click();await flush();
  assert.match(h.get('source-content').textContent,/title 为/);
  await h.get('close-source').click();assert.equal(h.get('source-panel').hidden,true);
});

test('complete context automatically loads more than twenty messages and the full long body',async()=>{
  const h=await harness({real:true,active:data=>({thread_id:data.tasks[0].thread_id,run_id:'fixture-live'}),chunkSize:1000,
    prepare:data=>{const d=data.calls['demo-call-after'];d.messages=Array.from({length:27},(_,index)=>({index,role:'human',text:'SHORT_PREVIEW',state:'available',fullText:index===25?'Synthetic paragraph '.repeat(1700)+'END_OF_LONG_BODY':'Complete synthetic message '+index}));d.message_count=27;}});
  assert.match(h.get('detail').textContent,/完整上下文已加载 · 27 条消息/);
  assert.match(h.get('detail').textContent,/END_OF_LONG_BODY/);
  assert.match(h.get('detail').textContent,/Complete synthetic message 26/);
  assert.ok(!/SHORT_PREVIEW|fixture_protocol|additional_kwargs|response_metadata/.test(h.get('detail').textContent));
  assert.ok(h.requests.some(r=>r.route==='/api/call'&&r.offset==='20'));
  assert.ok(h.requests.some(r=>r.route==='/api/part'&&Number(r.offset)>20000));
});

test('zero usage remains zero and absent cache metrics stay unknown',async()=>{
  const h=await harness({real:true,active:data=>({thread_id:data.tasks[0].thread_id,run_id:'fixture-live'}),prepare:data=>{
    data.calls['demo-call-after'].finish.usage={input_tokens:10,output_tokens:0,cache_read:0,cache_hit_rate:0};
  }});
  const stats=h.get('detail').querySelector('.call-statistics');assert.equal(stats.children.length,5);
  assert.match(stats.textContent,/输出 Token0/);assert.match(stats.textContent,/缓存命中率0.0%/);
  const other=await harness({real:true,active:data=>({thread_id:data.tasks[0].thread_id,run_id:'fixture-live'}),prepare:data=>{data.calls['demo-call-after'].finish.usage={input_tokens:10};}});
  assert.match(other.get('detail').querySelector('.call-statistics').textContent,/缓存命中率未提供/);
});

test('late context pages cannot overwrite a newly selected tool',async()=>{
  let release;
  const h=await harness({real:true,active:data=>({thread_id:data.tasks[0].thread_id,run_id:'fixture-live'}),respond:(route,p)=>{
    if(route==='/api/part'&&p.part==='message'&&p.index==='0')return new Promise(resolve=>{release=()=>resolve({text:JSON.stringify({type:'human',data:{content:'STALE_CONTEXT_BODY'}}),next_offset:null});});
  }});
  await find(h.get('timeline'),'工具调用').click();await flush();release();await flush();
  assert.match(h.get('detail').textContent,/Synthetic tool result/);
  assert.ok(!h.get('detail').textContent.includes('STALE_CONTEXT_BODY'));
  assert.ok(!h.requests.some(r=>r.route==='/api/part'&&r.part==='message'&&r.index==='1'));
});

test('source panel opens only on request and a missing source is explicit',async()=>{
  const h=await harness({real:true,active:data=>({thread_id:data.tasks[0].thread_id,run_id:'fixture-live'}),respond:(route,p)=>{
    if(route==='/api/source'&&p.path)return {state:'missing',reason:'not_found',reference:{message_id:'fixture-original'},text:'来源不可读取。',next_offset:null};
  }});
  assert.ok(!h.requests.some(r=>r.route==='/api/source'));
  await find(h.get('detail'),'查看本次历史摘要的来源').click();await flush();
  await find(h.get('source-content'),'查看来源').click();await flush();
  assert.match(h.get('source-content').textContent,/来源不可读取/);
  h.get('task-select').value='demo-run-baseline';
  const switching=h.get('task-select').listeners.change();
  assert.equal(h.get('source-panel').hidden,true,'task switch must close the old source immediately');
  await switching;
});

test('model return and later tool events refresh results without rereading the context',async()=>{
  const h=await harness({real:true,active:data=>({thread_id:data.tasks[0].thread_id,run_id:'fixture-live'}),prepare:data=>{data.calls['demo-call-after'].finish=null;}});
  assert.match(h.get('detail').textContent,/尚无已记录的模型返回/);
  const requestsBefore=h.requests.filter(r=>r.route==='/api/part'&&r.part==='message').length;
  const firstCard=h.get('detail').all().find(n=>n.className==='message-card');h.get('detail').scrollTop=130;
  h.context.RUN_DEMO.calls['demo-call-after'].finish={response_ref:'fixture-response',status:'succeeded',usage:{input_tokens:10,output_tokens:2},elapsed_ms:20};
  h.addEvent({id:'fixture-finish',kind:'model_call_finished',created_at:'2026-12-04T10:00:00Z',metadata:{call_id:'demo-call-after'}});
  await h.tick();await flush();
  assert.match(h.get('detail').textContent,/Synthetic public model response/);
  h.addEvent({id:'fixture-result',kind:'tool_result',created_at:'2026-12-04T10:00:01Z',metadata:{tool_call_id:'demo-tool-01'}});
  await h.tick();await flush();
  assert.equal(h.requests.filter(r=>r.route==='/api/part'&&r.part==='message').length,requestsBefore);
  assert.equal(h.get('detail').all().find(n=>n.className==='message-card'),firstCard);
  assert.equal(h.get('detail').scrollTop,130);
});

test('missing messages and invalid body cursors are never labelled complete',async()=>{
  const h=await harness({real:true,active:data=>({thread_id:data.tasks[0].thread_id,run_id:'fixture-live'}),prepare:data=>{data.calls['demo-call-after'].messages[1].state='missing';}});
  assert.match(h.get('detail').textContent,/当前上下文不完整/);
  assert.match(h.get('detail').textContent,/消息 2 不可读取/);
  assert.match(h.get('detail').textContent,/Synthetic public model response/);
  const bad=await harness({real:true,active:data=>({thread_id:data.tasks[0].thread_id,run_id:'fixture-live'}),respond:(route,p)=>{
    if(route==='/api/part'&&p.part==='message')return {text:'incomplete',next_offset:0};
  }});
  assert.match(bad.get('detail').textContent,/上下文未加载完整/);
  assert.ok(!bad.get('detail').textContent.includes('完整上下文已加载'));
});

test('empty response without tools explains the output limit instead of directing to absent tools',async()=>{
  const h=await harness({real:true,active:data=>({thread_id:data.tasks[0].thread_id,run_id:'fixture-live'}),
    prepare:data=>{const d=data.calls['demo-call-after'];d.finish.finish_reason='length';d.finish.usage.output_tokens=4096;d.start.max_output=4096;},
    respond:(route,p)=>{if(route==='/api/part'&&p.part==='response')return {text:JSON.stringify({type:'ai',data:{content:'',tool_calls:[]}}),next_offset:null};}
  });
  assert.match(h.get('detail').textContent,/输出达到上限/);
  assert.ok(!h.get('detail').textContent.includes('没有正文；请查看下方工具调用'));
  assert.equal(h.get('detail-state').textContent,'已达输出上限');
});

test('empty response with no end reason remains unknown rather than guessing truncation',async()=>{
  const h=await harness({real:true,active:data=>({thread_id:data.tasks[0].thread_id,run_id:'fixture-live'}),
    prepare:data=>{const d=data.calls['demo-call-after'];d.finish.usage.output_tokens=4096;d.start.max_output=4096;},
    respond:(route,p)=>{if(route==='/api/part'&&p.part==='response')return {text:JSON.stringify({type:'ai',data:{content:'',tool_calls:[]}}),next_offset:null};}
  });
  assert.equal(h.get('detail-state').textContent,'空返回');
  assert.match(h.get('detail').textContent,/记录不足以确认是否截断/);
  assert.ok(!h.get('detail').textContent.includes('没有正文；请查看下方工具调用'));
});

test('an empty public body only points to tools when parsed calls actually exist',async()=>{
  const h=await harness({real:true,active:data=>({thread_id:data.tasks[0].thread_id,run_id:'fixture-live'}),
    respond:(route,p)=>{
      if(route==='/api/part'&&p.part==='response')return {text:JSON.stringify({type:'ai',data:{content:'',tool_calls:[{id:'fixture-call',name:'fixture_lookup',args:{value:2}}]}}),next_offset:null};
      if(route==='/api/call-tools')return {items:[{name:'fixture_lookup',tool_call_id:'fixture-call',args:{value:2},result:null}],next_offset:null,state:'recorded'};
    }
  });
  assert.equal(h.get('detail-state').textContent,'已返回工具调用');
  assert.match(h.get('detail').textContent,/本次返回了工具调用/);
  assert.match(h.get('detail').textContent,/fixture_lookup/);
});

test('truncated public text stays visible along with its limit warning',async()=>{
  const h=await harness({real:true,active:data=>({thread_id:data.tasks[0].thread_id,run_id:'fixture-live'}),prepare:data=>{data.calls['demo-call-after'].finish.finish_reason='length';}});
  assert.equal(h.get('detail-state').textContent,'已达输出上限');
  assert.match(h.get('detail').textContent,/返回正文可能不完整/);
  assert.match(h.get('detail').textContent,/Synthetic public model response/);
});

test('invalid tool count explains an empty result without exposing protocol fields',async()=>{
  const h=await harness({real:true,active:data=>({thread_id:data.tasks[0].thread_id,run_id:'fixture-live'}),
    prepare:data=>{data.calls['demo-call-after'].finish.invalid_tool_call_count=1;},
    respond:(route,p)=>{if(route==='/api/part'&&p.part==='response')return {text:JSON.stringify({type:'ai',data:{content:'',tool_calls:[],additional_kwargs:{reasoning_content:'SYNTHETIC_PRIVATE_MARKER'}}}),next_offset:null};}
  });
  assert.equal(h.get('detail-state').textContent,'返回格式异常');
  assert.match(h.get('detail').textContent,/未通过解析的工具调用/);
  assert.ok(!h.get('detail').textContent.includes('SYNTHETIC_PRIVATE_MARKER'));
});

test('return classification distinguishes blank bodies, normal completion and provider restriction',async()=>{
  const h=await harness(),M=h.context.ConsoleModel;
  assert.equal(M.hasBody([]),false);assert.equal(M.hasBody('  '),false);
  assert.equal(M.hasBody([{type:'text',text:''}]),false);
  assert.equal(M.hasBody([{type:'text',text:'Public body'}]),true);
  const state=reason=>M.returnState({finish:{status:'succeeded',finish_reason:reason},start:{}},{data:{content:'',tool_calls:[]}});
  assert.match(state('stop').message,/正常结束/);assert.equal(state('content_filter').label,'返回受限');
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
  h.addEvent({id:'fixture-new',kind:'model_call_started',created_at:'2026-12-04T10:00:00Z',metadata:{stage:'new_fixture',call_id:'fixture-new-call'}});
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
