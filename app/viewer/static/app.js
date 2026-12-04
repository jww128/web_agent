(function(){
  'use strict';
  const M=window.ConsoleModel,D=window.RUN_DEMO,$=id=>document.getElementById(id);
  const S={
    demo:location.protocol==='file:'||new URLSearchParams(location.search).get('demo')==='1',tasks:[],task:null,events:[],cursor:null,kind:'all',search:'',node:null,selected:null,detail:null,tab:'context',epoch:0,busy:false,readMode:'live',active:null,liveRun:null
  }
  ;
  function E(tag,cls,content){
    const n=document.createElement(tag);
    if(cls)n.className=cls;
    if(content!==undefined)n.textContent=String(content);
    return n;
  }
  function B(label,cls,fn){
    const n=E('button',cls,label);
    n.type='button';
    n.addEventListener('click',fn);
    return n;
  }
  function O(value,label){
    const n=E('option','',label);
    n.value=value;
    return n;
  }
  const pretty=v=>typeof v==='string'?v:JSON.stringify(v,null,2),num=v=>v===null||v===undefined?'—':Number(v).toLocaleString('zh-CN');
  function empty(n,title,body){
    const x=E('div','empty');
    x.append(E('span','empty-symbol','⌘'),E('h3','',title),E('p','',body));
    n.replaceChildren(x);
  }
  function error(v){
    $('error').textContent=v||'';
    $('error').hidden=!v;
  }
  async function fetchJSON(route,p={
  }
  ){
    const r=await fetch(route+'?'+new URLSearchParams(p),{
      cache:'no-store'
    }
    );
    if(!r.ok)throw Error('读取失败（'+r.status+'），记录可能缺失或暂不可读取。');
    return r.json();
  }
  function demo(route,p){
    const t=p.thread_id||D.tasks[0].thread_id,c=D.calls[p.call_id];
    if(route==='/api/info')return {
      demo:true,services:{
        agent:{
          pid:4101,alive:true
        }
        ,rag:{
          pid:4102,alive:true
        }
        ,embedding:{
          pid:4103,alive:true
        }
      }
    }
    ;
    if(route==='/api/tasks')return {
      items:D.tasks,next_offset:null
    }
    ;
    if(route==='/api/task')return {
      graph:D.graph,coverage:'observed',counts:{
        model_call_started:t===D.tasks[0].thread_id?2:1,tool_call:1,context_compression:1
      }
      ,linked_calls:t===D.tasks[0].thread_id?2:1
    }
    ;
    if(route==='/api/timeline')return {
      items:p.cursor?[]:D.timeline(t),cursor:'done',has_more:false
    }
    ;
    if(route==='/api/calls')return {
      items:Object.values(D.calls).filter(c=>c.thread_id===t).map(c=>({
        ...c.start,call_id:c.call_id
      }
      )),next_after:null
    }
    ;
    if(route==='/api/call'){
      if(!c||c.thread_id!==t)throw Error('调用不属于所选任务');
      return structuredClone(c);
    }
    if(route==='/api/event')return {
      text:pretty(D.events[p.event_id]||{
      }
      ),next_offset:null
    }
    ;
    if(route==='/api/part'){
      let v;
      if(p.part==='tools')v=D.tools;
      else if(p.part==='options')v={
        model:c.start.model_requested,max_output:2048,extra:{
          fixture:true
        }
      }
      ;
      else if(p.part==='message'){
        const m=c.messages[p.index];
        v={
          type:m.role,data:{
            id:m.id,content:m.text
          }
        }
        ;
      }
      else v={
        type:'ai',data:{
          content:'已确认 SAMPLE-017 的 status 字段为 available，结论来自合成结果。',tool_calls:[]
        }
      }
      ;
      return {
        text:pretty(v),next_offset:null
      }
      ;
    }
    throw Error('未知演示路径');
  }
  const api=async(route,p={})=>{
    if(S.demo)return demo(route,p);
    if(S.readMode==='live'&&p.thread_id&&S.active?.thread_id===p.thread_id)p={...p,live_run_id:S.active.run_id};
    return fetchJSON(route,p);
  };

  function controls(info){
    S.controlInfo=info;
    const c=info.control||{},enabled=!S.demo&&!!info.control_token,stopping=!!c.stop_busy,
      running=!!c.run_busy||info.services?.agent?.alive===true,pending=!!S.commandPending;
    $('control-badge').textContent=enabled?'本机控制':'只读';
    $('start-agent').disabled=!enabled||pending||stopping||running;
    $('end-agent').disabled=!enabled||pending||stopping;
    $('stop-all').disabled=!enabled||pending||stopping;
    $('run-target').disabled=$('run-tip').disabled=!enabled||pending||stopping||running;
    $('run-hint').disabled=true;
    const names={idle:'待启动',starting:'正在准备依赖',running:'Agent 运行中',ending_agent:'正在结束 Agent',stopping_all:'正在全部停止',ended:'Agent 已结束',stopped:'停止操作已完成',failed:'操作未完成'};
    $('control-state').textContent=pending?'正在提交':!enabled?'只读模式':running&&c.phase==='idle'?'Agent 运行中':names[c.phase]||'等待状态';
    $('control-message').textContent=!enabled?(S.demo?'演示只展示合成数据，控制按钮不可用。':'控制未启用：请使用默认运行目录、Windows 环境及有效启动配置。'):
      c.phase==='failed'?'操作未完成'+(c.error?'（'+c.error+'）':'')+'。检查配置或进程状态后手动重试。':
      stopping?'先通知 Agent 收尾，超时后终止；未提交的结果保持未知。':
      c.phase==='starting'?'按 Embedding → RAG → Agent 顺序检查或启动，请等待。':
      c.exit_code!==null&&c.exit_code!==undefined?'Agent 进程退出码 '+c.exit_code+'；该数值不代表任务结论。':'Hint 尚未接入；任务输入仅在本次提交中传递。';
  }
  async function command(action){
    const info=S.controlInfo;
    if(S.commandPending||S.demo||!info?.control_token)return;
    const payload=action==='start'?{target:$('run-target').value,tip:$('run-tip').value}:{};
    if(action==='start'&&!payload.target.trim()){error('请先填写任务目标。');return;}
    S.commandPending=true;controls(info);error(null);
    try{
      const r=await fetch('/api/control/'+action,{method:'POST',headers:{'Content-Type':'application/json','X-Console-Token':info.control_token},body:JSON.stringify(payload),cache:'no-store'});
      if(!r.ok)throw Error(r.status===409?'已有控制操作正在进行，请等待状态更新。':'控制请求未完成（'+r.status+'），请检查状态后再操作。');
      const control=await r.json();
      if(action==='start')S.readMode='live';
      controls({...info,control});
      await current(await fetchJSON('/api/info'));
    }catch(e){error(e.message||'未收到控制结果，请刷新状态；不会自动重试。');}
    finally{S.commandPending=false;controls(S.controlInfo||info);}
  }
  function services(info){
    controls(info);
    $('services').replaceChildren();
    for(const [id,name,subtitle] of [['agent','Agent','单任务执行进程'],['rag','RAG','本地检索进程'],['embedding','Embedding','本地向量模型进程']]){
      const r=info.services?.[id],card=E('div','service'),text=E('div'),status=E('div','service-status'+(r?.alive?'':' unknown'));
      text.append(E('div','service-name',name),E('span','service-sub',subtitle+(r?' · PID '+r.pid:'')));
      status.append(E('span','dot'),document.createTextNode(r?.alive?'进程在运行':r?.alive===false?'已退出':r?'已登记':'未登记'));
      card.append(E('div','service-icon',name[0]),text,status);
      $('services').append(card);
    }
    $('connection').textContent=S.demo?'演示模式 · 合成数据':'本机连接';
    $('demo-link').href=S.demo?'?':'?demo=1';
    $('demo-link').textContent=S.demo?'连接本机记录':'查看演示';
  }
  function availableTasks(){
    const items=new Map(S.tasks.map(t=>[t.thread_id,t]));
    if(S.active)items.set(S.active.thread_id,{thread_id:S.active.thread_id});
    if(S.readMode==='manual'&&S.task&&!items.has(S.task))items.set(S.task,{thread_id:S.task});
    return [...items.values()];
  }
  function taskOptions(){
    $('task-select').replaceChildren(O('','手动选择任务后读取'),...availableTasks().map(t=>O(t.thread_id,t.thread_id+(t.thread_id===S.active?.thread_id?' · 当前运行':''))));
    $('task-select').value=S.task||'';
  }
  async function tasks(more=false){
    const page=await api('/api/tasks',more?{offset:S.nextTasks}:{});
    S.tasks=more?[...S.tasks,...page.items]:page.items;
    S.nextTasks=page.next_offset;
    $('more-tasks').hidden=page.next_offset===null;
    taskOptions();
    if(S.demo&&!S.task&&S.tasks.length)await task(S.tasks[0].thread_id,'demo');
  }
  function clearTask(message){
    S.epoch++;S.task=null;S.liveRun=null;S.events=[];S.cursor=null;S.node=null;S.highlight=null;
    S.selected=null;S.detail=null;S.info=null;S.more=false;
    error(null);taskOptions();renderTimeline();graph();details();$('metrics').replaceChildren();
    $('coverage').className='notice';$('coverage').textContent=message;
    $('detail-state').textContent='等待选择';
  }
  async function current(info,force=false){
    const previous=S.active;S.active=info.active_task||null;services(info);
    if(previous?.thread_id!==S.active?.thread_id||previous?.run_id!==S.active?.run_id)taskOptions();
    if(force)S.readMode='live';
    if(S.readMode!=='live')return false;
    if(!S.active){
      const message=info.services?.agent?.alive?'运行进程尚未提供可验证的任务绑定。可手动选择任务读取；不会自动读取历史。':'当前没有已确认运行中的 Agent。历史任务仅在手动选择后读取。';
      if(S.task||!S.emptyShown||$('coverage').textContent!==message){clearTask(message);S.emptyShown=true;}
      return false;
    }
    S.emptyShown=false;
    if(S.task!==S.active.thread_id||S.liveRun!==S.active.run_id||force){
      await task(S.active.thread_id,'live');return true;
    }
    return false;
  }
  async function task(id,mode='manual'){
    S.epoch++;S.readMode=mode;S.task=id;S.liveRun=mode==='live'?S.active?.run_id:null;
    S.events=[];S.cursor=null;S.node=null;S.selected=null;S.detail=null;S.info=null;S.highlight=null;
    $('task-select').value=id;$('timeline').scrollTop=0;
    error(null);details();
    const epoch=S.epoch;
    try{
      const info=await api('/api/task',{thread_id:id});
      if(epoch!==S.epoch)return;
      S.info=info;taskInfo();await timeline();
    }catch(e){if(epoch===S.epoch)error(e.message);}
  }

  function taskInfo(){
    const i=S.info||{
    }
    ,notice=$('coverage');
    notice.className='notice'+(S.demo?' demo':i.health?' warning':'');
    notice.textContent=S.demo?'合成演示：字段读取、上下文压缩与两次调用对照。数据不来自实际任务。':i.health?'观测记录曾写入失败，记录可能不完整；缺失信息不会被推测补齐。':i.coverage==='legacy'?'历史记录模式：显示已有请求与结果，未采集的节点尝试和组装过程会明确标记。':'内容按已有规则过滤。未闭合记录保持未知；服务进程存活不代表健康检查通过。';
    if(S.readMode==='manual'&&!S.demo)notice.textContent='手动读取 · 不自动刷新历史。'+notice.textContent;
    const c=i.counts||{
    }
    ;
    $('metrics').replaceChildren(...[['模型调用',c.model_call_started||0,'次'],['工具调用声明',c.tool_call||0,'次'],['压缩记录',c.context_compression||0,'条'],['调用来源关联',i.linked_calls||0,'次']].map(([label,v,unit])=>{
      const n=E('div','metric'),value=E('div','metric-value',num(v));
      value.append(E('small','',unit));
      n.append(E('div','metric-label',label),value);
      return n;
    }
    ));
    graph();
  }
  function graph(){
    const h=$('graph'),g=S.info?.graph||{
    }
    ,index=M.indexes(S.events),nodes=g.nodes?.length?g.nodes:[...new Set(S.events.map(e=>M.nodeFor(e,index)).filter(Boolean))];
    h.replaceChildren();
    if(!nodes.length){
      empty(h,'暂无图结构记录','旧记录的请求与结果仍可查看。');
      return;
    }
    const canvas=E('div','graph-canvas'),svg=document.createElementNS('http://www.w3.org/2000/svg','svg');
    svg.setAttribute('class','graph-wires');
    svg.setAttribute('viewBox','0 0 220 '+nodes.length*86);
    svg.setAttribute('aria-hidden','true');
    for(const [a,b] of g.edges||[]){
      const x=nodes.indexOf(a),y=nodes.indexOf(b);
      if(x<0||y<0)continue;
      const p=document.createElementNS(svg.namespaceURI,'path'),y1=x*86+34,y2=y*86+34;
      p.setAttribute('d',y===x+1?`M88 ${y1+28} L88 ${y2-34}`:`M191 ${y1} C216 ${y1},216 ${y2},191 ${y2}`);
      p.setAttribute('stroke',S.node===a||S.node===b?'#5de2bc':'#3c5067');
      p.setAttribute('fill','none');
      p.setAttribute('stroke-width','1.2');
      svg.append(p);
    }
    canvas.append(svg);
    const latest=new Map();
    for(const e of S.events)if(e.metadata?.node&&e.kind.startsWith('node_'))latest.set(e.metadata.node,e);
    for(const name of nodes){
      const last=latest.get(name),row=E('div','graph-row'),n=B('','graph-node'+(S.node===name?' selected':'')+(S.highlight===name?' highlighted':''),()=>{
        S.node=S.node===name?null:name;
        graph();
        renderTimeline();
      }
      );
      n.setAttribute('aria-pressed',String(S.node===name));
      const label=E('span','node-label',name.replaceAll('_',' '));
      label.append(E('span','node-mini-status',last?.kind==='node_finished'?'完成':last?.kind==='node_failed'?'异常':last?'待闭合':'未见执行'));
      n.append(label,E('span','node-id',name));
      row.append(n);
      canvas.append(row);
    }
    h.append(canvas);
    if(g.edges?.length){
      const edges=E('details','graph-edges');
      edges.append(E('summary','','查看完整连线'),document.createTextNode(g.edges.map(e=>e.join(' → ')).join('\n')));
      h.append(edges);
    }
  }
  function filters(){
    $('filters').replaceChildren(...[['all','全部'],['model','模型'],['tool','工具'],['node','节点'],['context','上下文']].map(([id,label])=>B(label,'filter'+(S.kind===id?' active':''),()=>{
      S.kind=id;
      filters();
      renderTimeline();
    }
    )));
  }
  async function timeline(){
    if(!S.task||S.busy===S.epoch)return;
    const epoch=S.epoch,t=S.task;
    S.busy=epoch;
    try{
      const p=await api('/api/timeline',{
        thread_id:t,...(S.cursor?{
          cursor:S.cursor
        }
        :{
        }
        ),limit:100
      }
      );
      if(epoch!==S.epoch)return;
      if(p.items.length){
        const info=await api('/api/task',{
          thread_id:t
        }
        );
        if(epoch!==S.epoch)return;
        S.info=info;
        taskInfo();
      }
      const ids=new Set(S.events.map(e=>e.id));
      S.events.push(...p.items.filter(e=>!ids.has(e.id)));
      S.cursor=p.cursor;
      S.more=p.has_more;
      $('more-events').hidden=!S.more;
      if(p.items.length)renderTimeline(true);
      graph();
      const selectedCall=S.detail?.call_id;
      if(selectedCall&&p.items.some(e=>(e.kind==='model_call_finished'||e.kind==='model_link')&&(e.metadata?.call_id||e.call_id)===selectedCall)){
        const updated=await api('/api/call',{
          thread_id:t,call_id:selectedCall
        }
        );
        if(epoch===S.epoch&&S.detail?.call_id===selectedCall){
          Object.assign(S.detail,{
            finish:updated.finish,manifest:updated.manifest,node_execution_id:updated.node_execution_id
          }
          );
          details();
        }
      }
      if(!S.selected&&S.events.length)await select(S.events.filter(e=>e.kind==='model_call_started').at(-1)||S.events.at(-1));
    }
    catch(e){
      if(epoch===S.epoch)error(e.message);
    }
    finally{
      if(S.busy===epoch)S.busy=null;
    }
  }
  function renderTimeline(follow=false){
    const rows=M.visible(S.events,{
      kind:S.kind,node:S.node,search:S.search
    }
    ),h=$('timeline'),oldTop=h.scrollTop,nearBottom=h.scrollHeight-(h.clientHeight||0)-oldTop<=48;
    h.replaceChildren();
    $('timeline-total').textContent=rows.length;
    $('event-count').textContent='已读取 '+S.events.length+' 条记录';
    $('more-events').hidden=!S.more;
    if(!rows.length){
      empty(h,S.task?'没有匹配的记录':'等待当前运行任务',S.task?'调整节点、类型或搜索条件。':'历史任务只在手动选择后读取。');
      return;
    }
    for(const e of rows){
      const c=M.category(e),n=B('','timeline-item'+(S.selected?.id===e.id?' selected':''),()=>select(e)),body=E('span','event-content'),meta=E('span','event-meta',e.metadata?.stage||c);
      const call=e.metadata?.call_id||e.tool_call_id||e.metadata?.tool_call_id;
      if(call)meta.append(E('span','',call.slice(0,15)));
      if(e.metadata?.elapsed_ms!==undefined)meta.append(E('span','',M.duration(e.metadata.elapsed_ms)));
      body.append(E('span','event-title',M.title(e)),meta);
      n.append(E('span','event-icon '+c,{
        model:'LM',tool:'T',node:'N',context:'C',other:'·'
      }
      [c]),body,E('time','event-time',M.time(e.created_at)));
      n.setAttribute('aria-pressed',String(S.selected?.id===e.id));
      h.append(n);
    }
    if(follow&&$('follow').checked&&nearBottom)h.scrollTop=h.scrollHeight;
    else h.scrollTop=oldTop;
  }
  async function select(e){
    S.selected=e;
    S.detail=null;
    S.tab='context';
    S.highlight=M.nodeFor(e,M.indexes(S.events));
    renderTimeline();
    graph();
    const call=e.metadata?.call_id||e.call_id,t=S.task,epoch=S.epoch;
    $('detail-title').textContent=call?'模型调用详情':M.category(e)==='tool'?'工具调用详情':'执行记录详情';
    $('detail-state').textContent='读取中';
    empty($('detail'),'正在读取','读取已有记录，不重新执行任何调用。');
    try{
      const result=call?await api('/api/call',{
        thread_id:t,call_id:call
      }
      ):{
        event:e,thread:t
      }
      ;
      if(epoch!==S.epoch||S.selected?.id!==e.id)return;
      S.detail=result;
      details();
    }
    catch(x){
      empty($('detail'),'记录不可读取',x.message);
      $('detail-state').textContent='内容缺失';
    }
  }
  function meta(items){
    const n=E('div','meta-grid');
    for(const [name,v] of items){
      const item=E('div');
      item.append(E('span','meta-label',name),E('span','meta-value',v??'—'));
      n.append(item);
    }
    return n;
  }
  async function textPage(n,actions,route,params){
    try{
      let p=await api(route,params);
      n.textContent=p.text;
      actions.replaceChildren();
      if(p.next_offset!==null){
        let offset=p.next_offset;
        const more=B('继续加载正文','text-button',async()=>{
          try{
            p=await api(route,{
              ...params,offset
            }
            );
            n.textContent+=p.text;
            offset=p.next_offset;
            more.hidden=offset===null;
          }
          catch(e){
            error(e.message);
          }
        }
        );
        actions.append(more);
      }
    }
    catch(e){
      n.textContent=e.message;
    }
  }
  function details(){
    const h=$('detail'),tabs=$('detail-tabs'),d=S.detail;
    h.replaceChildren();
    tabs.replaceChildren();
    if(!d){
      empty(h,'从一次调用开始','选择时间线记录，查看上下文和结果。');
      return;
    }
    if(d.event){
      const e=d.event;
      $('detail-state').textContent=e.kind.includes('failed')?'执行异常':'已有记录';
      h.append(E('h3','inspector-heading',M.title(e)),meta([['时间',new Date(e.created_at).toLocaleString('zh-CN')],['执行尝试',e.node_execution_id||'未采集'],['调用标识',e.tool_call_id||e.metadata?.tool_call_id||'—'],['耗时',M.duration(e.metadata?.elapsed_ms)]]));
      if(e.event_id){
        const body=E('pre','code','读取中…'),actions=E('div','message-actions');
        h.append(body,actions);
        textPage(body,actions,'/api/event',{
          thread_id:d.thread,event_id:e.event_id
        }
        );
      }
      else h.append(E('pre','code',pretty(e.metadata)),E('div','notice','开始、返回与持久化结果是不同阶段；未见结束或结果记录时保持未知。'));
      return;
    }
    const done=d.finish;
    $('detail-state').textContent=done?.status==='succeeded'?'已完成':done?.status==='failed'?'调用失败':done?.status==='cancelled'?'已中断':'结束记录未知';
    $('detail-state').className='pill'+(!done||done.status!=='succeeded'?' warning':'');
    for(const [id,label] of [['context','上下文'],['sources','组装来源'],['response','响应'],['tools','工具 schema'],['options','请求配置']])tabs.append(B(label,'detail-tab'+(S.tab===id?' active':''),()=>{
      S.tab=id;
      details();
    }
    ));
    if(S.tab==='context'){
      h.append(E('h3','inspector-heading','最终请求 · 组装层投影'),E('p','muted',d.message_count+' 条有序消息 · 可展开完整协议字段'),meta([['调用 ID',d.call_id],['模型',d.start.model_requested],['输入估计',num(d.start.estimated_input)+' tokens'],['输入 / 输出用量',num(done?.usage?.input_tokens)+' / '+num(done?.usage?.output_tokens)],['耗时',M.duration(done?.elapsed_ms)],['执行尝试',d.node_execution_id||'未采集']]));
      for(const m of d.messages){
        const source=d.manifest.messages?.find(x=>x.index===m.index),card=E('article','message-card'),heading=E('div','message-header'),body=E('pre','code',m.text||'正文为空，可展开协议字段');
        heading.append(E('span','role',m.role),E('span','','消息 '+String(m.index+1).padStart(2,'0')),E('span','source-chip',M.sources[source?.source]||'未采集'));
        card.append(heading,body);
        if(m.state==='available'){
          const actions=E('div','message-actions');
          actions.append(B('展开完整消息与协议字段','text-button',()=>textPage(body,actions,'/api/part',{
            thread_id:d.thread_id,call_id:d.call_id,part:'message',index:m.index
          }
          )));
          card.append(actions);
        }
        h.append(card);
      }
      if(d.next_offset!==null)h.append(B('继续读取消息','load-more',async()=>{
        try{
          const p=await api('/api/call',{
            thread_id:d.thread_id,call_id:d.call_id,offset:d.next_offset
          }
          );
          d.messages.push(...p.messages);
          d.next_offset=p.next_offset;
          details();
        }
        catch(e){
          error(e.message);
        }
      }
      ));
    }
    else if(S.tab==='sources'){
      h.append(E('h3','inspector-heading','这份上下文如何组成'));
      if(d.manifest.coverage!=='captured')h.append(E('div','notice warning',d.manifest.coverage==='legacy'?'这次调用没有采集组装过程；最终请求仍可查看。':'部分来源由调用方直接组装，详细处理原因尚未采集。'));
      for(const step of d.manifest.steps||[])h.append(E('div','step',step.kind==='request_preflight'?'请求预算检查 · '+step.guard_tokens+' / '+step.input_budget+' tokens · '+(step.passed?'通过':'超限'):(step.kind==='context_build'?'上下文组装':'请求投影')+' · '+step.input_count+' 条输入 → '+step.output_count+' 条输出'));
      const table=E('table','data-table'),header=E('tr');
      for(const label of ['位置','来源','转换 / 原因'])header.append(E('th','',label));
      table.append(header);
      for(const row of d.manifest.messages||[]){
        const tr=E('tr');
        tr.append(E('td','',row.index+1),E('td','',M.sources[row.source]||row.source),E('td','',(row.transform||'保留')+' / '+row.reason));
        table.append(tr);
        if(Object.keys(row.references||{
        }
        ).length){
          const refs=E('tr'),cell=E('td','muted',pretty(row.references));
          cell.colSpan=3;
          refs.append(cell);
          table.append(refs);
        }
      }
      const wrap=E('div','table-wrap');
      wrap.append(table);
      h.append(wrap);
    }
    else{
      const captions={
        response:'模型公开响应',tools:'本次工具 schema',options:'模型配置与请求选项'
      }
      ,body=E('pre','code','读取中…'),actions=E('div','message-actions');
      h.append(E('h3','inspector-heading',captions[S.tab]),body,actions);
      textPage(body,actions,'/api/part',{
        thread_id:d.thread_id,call_id:d.call_id,part:S.tab
      }
      );
    }
  }
  async function compare(){
    if(!S.demo)S.readMode='manual';
    S.compareEpoch=(S.compareEpoch||0)+1;
    const epoch=S.compareEpoch;
    $('observe-view').hidden=true;
    $('compare-view').hidden=false;
    $('observe-tab').classList.remove('active');
    $('compare-tab').classList.add('active');
    const controls=$('compare-controls');
    controls.replaceChildren();
    const sides=[];
    for(const name of ['A','B']){
      const box=E('div','compare-selector'),t=E('select'),c=E('select');
      t.setAttribute('aria-label',name+' 侧任务');
      c.setAttribute('aria-label',name+' 侧调用');
      t.append(O('','选择任务'),...availableTasks().map(task=>O(task.thread_id,task.thread_id)));
      t.value=S.task||'';
      box.append(E('label','',name+' / 任务与调用'),t,c);
      controls.append(box);
      const side={
        t,c,box
      }
      ;
      sides.push(side);
      t.addEventListener('change',async()=>{
        await choices(side,name==='B');
        await render();
      }
      );
      c.addEventListener('change',()=>render());
    }
    async function choices(side,last=false){
      if(!side.t.value){side.c.replaceChildren(O('','先选择任务'));return;}
      const t=side.t.value,p=await api('/api/calls',{
        thread_id:t
      }
      );
      side.c.replaceChildren(...p.items.map(c=>O(c.call_id,(c.stage||c.role)+' · '+c.call_id)));
      if(last&&p.items.length)side.c.value=p.items.at(-1).call_id;
      side.box.querySelector('.text-button')?.remove();
      if(p.next_after!==null){
        let after=p.next_after;
        const more=B('更多调用','text-button',async()=>{
          const next=await api('/api/calls',{
            thread_id:t,after
          }
          );
          side.c.append(...next.items.map(c=>O(c.call_id,(c.stage||c.role)+' · '+c.call_id)));
          after=next.next_after;
          more.hidden=after===null;
        }
        );
        side.box.append(more);
      }
    }
    async function render(){
      const n=$('compare-content'),selection=sides.map(s=>[s.t.value,s.c.value]);
      if(selection.some(s=>!s[1])){
        empty(n,'需要两次调用','可以选择同一任务或不同任务。');
        return;
      }
      const ticket=JSON.stringify(selection);
      empty(n,'正在读取对照','只读取已保存的请求和已知指标。');
      try{
        const values=await Promise.all(selection.map(async([t,c])=>{
          const d=await api('/api/call',{
            thread_id:t,call_id:c
          }
          );
          while(d.next_offset!==null&&d.messages.length<500){
            const p=await api('/api/call',{
              thread_id:t,call_id:c,offset:d.next_offset
            }
            );
            d.messages.push(...p.messages);
            d.next_offset=p.next_offset;
          }
          return d;
        }
        ));
        if(epoch!==S.compareEpoch||ticket!==JSON.stringify(sides.map(s=>[s.t.value,s.c.value])))return;
        n.replaceChildren();
        const diff=M.compare(...values);
        n.append(E('p','comparison-note',diff.filter(r=>r.state==='different').length+' 个消息位置不同，'+diff.filter(r=>r.state==='unknown').length+' 个位置不可核对。对照使用完整过滤后消息指纹，下面显示正文预览。'+(values.some(v=>v.next_offset!==null)?' 当前仅比较前 500 条消息。':'')+' 完整协议字段请在调用详情中查看。工具 schema：'+(values[0].start.tools_hash&&values[1].start.tools_hash?(values[0].start.tools_hash===values[1].start.tools_hash?'相同。':'不同。'):'未提供指纹。')+(values[0].start.model_requested!==values[1].start.model_requested?'两侧模型不同。':'')+(values[0].start.stage!==values[1].start.stage?'两侧阶段不同。':'')));
        const grid=E('div','compare-grid');
        values.forEach((d,i)=>{
          const column=E('div','compare-column');
          column.append(E('h3','inspector-heading',(i?'B':'A')+' · '+d.call_id),E('p','muted',d.thread_id+' / '+d.start.stage));
          const stats=E('div','comparison-metrics');
          for(const [label,value] of [['输入 tokens',num(d.finish?.usage?.input_tokens)],['输出 tokens',num(d.finish?.usage?.output_tokens)],['耗时',M.duration(d.finish?.elapsed_ms)]]){
            const item=E('div','mini-stat',label);
            item.append(E('strong','',value));
            stats.append(item);
          }
          column.append(stats);
          d.messages.forEach((m,j)=>{
            const card=E('article','message-card '+(diff[j]?.same?'same':'changed')),head=E('div','message-header');
            head.append(E('span','role',m.role),E('span','','消息 '+(m.index+1)));
            card.append(head,E('pre','code',m.text));
            column.append(card);
          }
          );
          grid.append(column);
        }
        );
        n.append(grid);
      }
      catch(e){
        empty(n,'对照不可读取',e.message);
      }
    }
    try{
      await Promise.all(sides.map((s,i)=>choices(s,i===1)));
      await render();
    }
    catch(e){
      empty($('compare-content'),'无法读取调用',e.message);
    }
  }
  $('run-form').addEventListener('submit',e=>{e.preventDefault();return command('start');});
  $('end-agent').addEventListener('click',()=>command('end-agent'));
  $('stop-all').addEventListener('click',()=>command('stop-all'));
  $('task-select').addEventListener('change',()=>{
    const id=$('task-select').value;
    if(id)return task(id,S.demo?'demo':'manual');
    S.readMode='manual';clearTask('请选择任务后读取。');
  });
  $('history-tasks').addEventListener('click',()=>tasks().catch(e=>error(e.message)));
  $('live-task').addEventListener('click',async()=>{
    try{
      error(null);
      if(S.demo)await task(S.tasks[0].thread_id,'demo');
      else await current(await api('/api/info'),true);
    }catch(e){error(e.message);}
  });
  $('timeline').addEventListener('scroll',()=>{
    const list=$('timeline');
    if(list.scrollHeight-list.clientHeight-list.scrollTop>48)$('follow').checked=false;
  });
  $('follow').addEventListener('change',()=>{if($('follow').checked)$('timeline').scrollTop=$('timeline').scrollHeight;});
  $('search').addEventListener('input',()=>{S.search=$('search').value;renderTimeline();});
  $('clear-node').addEventListener('click',()=>{S.node=null;graph();renderTimeline();});
  $('more-events').addEventListener('click',()=>timeline());
  $('more-tasks').addEventListener('click',()=>tasks(true).catch(e=>error(e.message)));
  $('refresh').addEventListener('click',async()=>{
    try{
      error(null);
      if(!S.demo&&S.readMode==='live'){
        const loaded=await current(await api('/api/info'));
        if(!loaded&&S.active&&S.task)await timeline();
      }else if(S.task){
        S.info=await api('/api/task',{thread_id:S.task});taskInfo();await timeline();
      }else if(S.demo)await tasks();
      if(S.demo||S.readMode==='manual')services(await api('/api/info'));
    }catch(e){error(e.message);}
  });
  $('compare-tab').addEventListener('click',()=>compare());
  $('observe-tab').addEventListener('click',()=>{
    $('observe-view').hidden=false;$('compare-view').hidden=true;
    $('observe-tab').classList.add('active');$('compare-tab').classList.remove('active');
  });

  async function start(){
    filters();
    try{
      if(!S.demo){
        const info=await fetchJSON('/api/info');S.demo=info.demo;
        if(S.demo)services(info);else await current(info);
      }else services(demo('/api/info',{}));
      if(S.demo)await tasks();
      setInterval(async()=>{
        try{
          if(!S.demo&&document.visibilityState!=='hidden'){
            const loaded=await current(await api('/api/info'));
            if(!loaded&&S.readMode==='live'&&S.active&&S.task)await timeline();
          }
        }catch(e){error(e.message);}
      },2000);
    }catch(e){
      error(e.message);$('connection').textContent='连接不可用';
      empty($('timeline'),'无法连接记录接口','可以直接打开本地 HTML 查看演示，或启动本机观测入口。');
    }
  }

  start();
}
)();
