(function(root){
  'use strict';
  const $=id=>document.getElementById(id),mounted=new WeakMap();
  let sourceTicket=0;
  function E(tag,cls,text){const n=document.createElement(tag);if(cls)n.className=cls;if(text!==undefined)n.textContent=String(text);return n;}
  function B(text,fn){const n=E('button','text-button',text);n.type='button';n.addEventListener('click',fn);return n;}
  const role=value=>({human:'user',ai:'assistant'}[value]||value||'unknown');
  function value(host,data){
    if(typeof data==='string'){
      try{const parsed=JSON.parse(data);if(parsed&&typeof parsed==='object'){value(host,parsed);return;}}catch{}
      host.append(E('pre','body-text',data||'（正文为空）'));return;
    }
    if(Array.isArray(data)){for(const item of data){if(item?.type==='text')value(host,item.text);else value(host,item);}if(!data.length)host.append(E('p','muted','无'));return;}
    if(data&&typeof data==='object'){
      const list=E('dl','body-fields');
      for(const [key,item] of Object.entries(data)){
        if(key==='reasoning_content'||key==='invalid_tool_calls')continue;
        const body=E('dd');value(body,item);list.append(E('dt','',key),body);
      }
      host.append(list);return;
    }
    host.append(E('span','body-scalar',data===null||data===undefined?'未提供':String(data)));
  }
  function section(title){const n=E('section','call-section');n.append(E('h3','inspector-heading',title));return n;}
  async function allText(api,route,params,valid,first=null){
    let offset=0,text='',page=first&&typeof first.text==='string'?first:null;
    while(valid()){
      if(!page)page=await api(route,{...params,offset});if(!valid())return null;
      text+=page.text;
      if(page.next_offset===null)return text;
      if(!Number.isInteger(page.next_offset)||page.next_offset<=offset)throw Error('分页位置无效，未加载完整。');
      offset=page.next_offset;
      page=null;
    }
    return null;
  }
  async function protocol(api,d,part,index,valid){
    const text=await allText(api,'/api/part',{thread_id:d.thread_id,call_id:d.call_id,part,...(index===undefined?{}:{index})},valid);
    return text===null?null:JSON.parse(text);
  }
  function messageCard(host,message,index){
    const card=E('article','message-card'),heading=E('div','message-header'),body=E('div','message-body');
    heading.append(E('span','role',role(message.type)),E('span','','消息 '+(index+1)));card.append(heading,body);host.append(card);
    value(body,message.data.content);
    for(const call of message.data.tool_calls||[]){body.append(E('p','tool-label','工具调用 · '+call.name));value(body,call.args);}
    if(message.data.tool_call_id)body.append(E('p','muted','工具结果 · '+(message.data.name||message.data.tool_call_id)));
    return card;
  }
  function closeSource(){sourceTicket++;$('source-panel').hidden=true;}
  async function sources(api,d,origin,valid,path=''){
    const ticket=++sourceTicket,panel=$('source-panel'),host=$('source-content');
    const current=()=>ticket===sourceTicket&&valid();
    panel.hidden=false;host.replaceChildren(E('p','muted','正在读取引用来源…'));
    const params={thread_id:d.thread_id,call_id:d.call_id,origin,path};
    async function show(nextPath){if(current())await sources(api,d,origin,valid,nextPath);}
    try{
      const page=await api('/api/source',params);if(!current())return;
      host.replaceChildren();
      if(!path){
        host.append(E('h3','inspector-heading','引用的具体内容'));
        let next=page;
        const list=E('div','source-links');host.append(list);
        const add=p=>{for(const item of p.items)list.append(B('查看来源 · '+item.reference.message_id,()=>show(item.path)));};
        add(next);
        if(!next.items.length)host.append(E('p','muted','这条消息没有已记录的来源引用。'));
        if(next.next_offset!==null){const more=B('更多来源',async()=>{try{next=await api('/api/source',{...params,offset:next.next_offset});if(current()){add(next);more.hidden=next.next_offset===null;}}catch(e){if(current())host.append(E('p','notice warning','来源列表未加载完整：'+e.message));}});host.append(more);}
        return;
      }
      const nav=E('div','source-links');nav.append(B('全部直接引用',()=>show('')));
      const parts=path.split('.');for(let i=1;i<parts.length;i++){const parent=parts.slice(0,i).join('.');nav.append(B('返回第 '+i+' 层',()=>show(parent)));}host.append(nav);
      host.append(E('h3','inspector-heading',page.reference?.message_id||'来源原文'));
      if(page.state!=='available'){const reasons={outside_committed_range:'来源不在本次调用范围内',invalid_record:'引用或原文版本不一致',not_found:'原文记录缺失',unreadable:'原文当前不可读取'};host.append(E('p','notice warning','来源不可读取 · '+(reasons[page.reason]||'记录缺失或格式无效')));return;}
      host.append(E('p','source-caption',role(page.role)+' · 引用指向当时保存的消息版本'));
      const body=E('div');host.append(body);
      const complete=await allText(api,'/api/source',params,current,page);if(!current())return;value(body,complete);
      let children=page;
      const list=E('div','source-links');host.append(list);
      const add=p=>{for(const item of p.sources||[])list.append(B((item.label||'继续查看来源')+' · '+item.reference.message_id,()=>show(item.path)));};add(children);
      if(children.next_sources_offset!==null&&children.next_sources_offset!==undefined){const more=B('更多直接来源',async()=>{try{children=await api('/api/source',{...params,sources_offset:children.next_sources_offset});if(current()){add(children);more.hidden=children.next_sources_offset===null;}}catch(e){if(current())host.append(E('p','notice warning','来源列表未加载完整：'+e.message));}});host.append(more);}
      if(page.window_available)host.append(B('查看此次压缩前内容',async()=>{
        if(!current())return;
        const window=E('div','source-window');host.append(window);let item=0;
        try{
          while(current()){
            const p=await api('/api/source',{...params,mode:'window',item});if(!current())return;
            const text=await allText(api,'/api/source',{...params,mode:'window',item},current,p);if(!current())return;
            const card=E('article','message-card');card.append(E('p','source-caption',p.segment+' · '+role(p.role)));value(card,text);window.append(card);
            if(p.next_item===null)break;item=p.next_item;
          }
        }catch(e){if(current())window.append(E('p','notice warning','压缩前内容未加载完整：'+e.message));}
      }));
    }catch(e){if(current())host.replaceChildren(E('p','notice warning','来源不可读取：'+e.message));}
  }
  async function context(view,d,api,valid){
    const host=view.context,progress=E('p','muted','正在加载完整上下文…');host.append(progress);
    if(d.start.summary_ref)host.append(B('查看本次历史摘要的来源',()=>sources(api,d,'summary',valid)));
    let messages=d.messages.slice(),next=d.next_offset,index=0,missing=0;
    try{
      while(valid()){
        for(const entry of messages){
          if(!valid())return;
          if(entry.index!==index+missing)throw Error('消息顺序不完整');
          if(entry.state==='missing'){host.append(E('p','notice warning','消息 '+(entry.index+1)+' 不可读取。'));missing++;continue;}
          const message=await protocol(api,d,'message',entry.index,valid);if(!valid())return;
          const card=messageCard(host,message,entry.index);index++;
          if(entry.has_sources||message.data.additional_kwargs?.history_reference||message.data.additional_kwargs?.history_sources)card.append(B('查看来源',()=>sources(api,d,'message:'+entry.index,valid)));
          progress.textContent='完整上下文加载中 · '+index+' / '+d.message_count+' 条消息';
        }
        if(next===null)break;
        const page=await api('/api/call',{thread_id:d.thread_id,call_id:d.call_id,offset:next});if(!valid())return;
        if(page.next_offset!==null&&page.next_offset<=next)throw Error('消息分页位置无效');messages=page.messages;next=page.next_offset;
      }
      if(!valid())return;
      if(index+missing!==d.message_count)throw Error('消息数量与记录不一致');
      progress.textContent='消息正文已加载，正在加载本次工具定义…';
      const tools=await protocol(api,d,'tools',undefined,valid);if(!valid())return;
      const box=E('details','available-tools');box.append(E('summary','','本次发送的工具定义（'+tools.length+'）'));value(box,tools);host.append(box);
      progress.textContent=missing?'部分消息不可读取，当前上下文不完整。':'完整上下文已加载 · '+index+' 条消息';
    }catch(e){if(valid())progress.textContent='上下文未加载完整：'+e.message;}
  }
  function statistics(host,d){
    const usage=d.finish?.usage||{},rows=[['输入 Token',usage.input_tokens],['输出 Token',usage.output_tokens],['缓存命中 Token',usage.cache_read],['缓存命中率',usage.cache_hit_rate===null||usage.cache_hit_rate===undefined?null:(usage.cache_hit_rate*100).toFixed(1)+'%'],['调用耗时',d.finish?.elapsed_ms===null||d.finish?.elapsed_ms===undefined?null:root.ConsoleModel.duration(d.finish.elapsed_ms)]];
    host.replaceChildren(E('h3','inspector-heading','4 · Token 与缓存'));
    const grid=E('div','call-statistics');for(const [name,item] of rows){const n=E('div');n.append(E('span','meta-label',name),E('strong','',item===null||item===undefined?'未提供':item));grid.append(n);}host.append(grid);
  }
  async function tail(view,d,api,valid){
    const ticket=++view.tailTicket,current=()=>valid()&&ticket===view.tailTicket;
    statistics(view.stats,d);
    if(d.finish?.response_ref){
      try{const response=await protocol(api,d,'response',undefined,current);if(!current())return;
        view.response.replaceChildren(E('h3','inspector-heading','2 · 模型返回'));
        const state=root.ConsoleModel.returnState(d,response);
        $('detail-state').textContent=state.label;
        if(state.message)view.response.append(E('p','notice'+(state.kind==='warning'?' warning':''),state.message));
        if(root.ConsoleModel.hasBody(response.data.content))value(view.response,response.data.content);
      }catch(e){if(current())view.response.replaceChildren(E('h3','inspector-heading','2 · 模型返回'),E('p','notice warning','模型返回不可读取：'+e.message));}
    }else view.response.replaceChildren(E('h3','inspector-heading','2 · 模型返回'),E('p','muted',d.finish?.status==='failed'?'本次调用失败，没有已记录的返回正文。':'尚无已记录的模型返回。'));
    const host=view.tools;host.replaceChildren(E('h3','inspector-heading','3 · 本次工具调用与结果'));
    try{
      let offset=0,count=0;
      while(current()){
        const page=await api('/api/call-tools',{thread_id:d.thread_id,call_id:d.call_id,offset});if(!current())return;
        for(const item of page.items){
          const card=E('article','message-card');card.append(E('h4','tool-label',item.name||'未命名工具'),E('p','source-caption','调用参数'));value(card,item.args);
          card.append(E('p','source-caption','工具结果 · '+(item.result?.available?item.result.state==='error'?'执行失败':'已记录':'未知')));
          const body=E('div');card.append(body);host.append(card);
          if(item.result?.available){
            const text=await allText(api,'/api/tool',{thread_id:d.thread_id,tool_call_id:item.tool_call_id},current,item.result);if(!current())return;value(body,text);
          }else value(body,item.result?.text||'结果尚未记录或无法精确关联。');
          count++;
        }
        if(page.next_offset===null){if(!count)host.append(E('p','muted',page.state==='pending'?'等待模型返回工具调用。':'本次没有工具调用。'));break;}
        if(page.next_offset<=offset)throw Error('工具分页位置无效');offset=page.next_offset;
      }
    }catch(e){if(current())host.append(E('p','notice warning','工具信息未加载完整：'+e.message));}
  }
  function render(host,d,api,valid){
    let view=mounted.get(host);
    if(!view||view.detail!==d){
      view={detail:d,context:section('1 · 发送给模型的完整上下文'),response:section('2 · 模型返回'),tools:section('3 · 本次工具调用与结果'),stats:section('4 · Token 与缓存'),tailTicket:0};
      mounted.set(host,view);host.replaceChildren(view.context,view.response,view.tools,view.stats);context(view,d,api,valid);
    }
    return tail(view,d,api,valid);
  }
  async function tool(host,e,thread,api,valid){
    const key=e.tool_call_id||e.metadata?.tool_call_id;
    let view=mounted.get(host);
    if(!view||view.toolEvent!==e){
      view={toolEvent:e,title:E('h3','inspector-heading'),args:E('div'),resultTitle:E('h3','inspector-heading'),body:E('div'),toolTicket:0};
      mounted.set(host,view);host.replaceChildren(view.title,E('p','source-caption','调用参数'),view.args,view.resultTitle,view.body);
    }
    const ticket=++view.toolTicket,current=()=>valid()&&ticket===view.toolTicket;
    try{
      const info=await api('/api/tool',{thread_id:thread,tool_call_id:key});if(!current())return;
      view.title.textContent=info.name||'工具调用';view.args.replaceChildren();value(view.args,info.args||'未记录调用参数');
      view.resultTitle.textContent='工具结果 · '+(info.available?info.state==='error'?'执行失败':'已记录':'未知');
      const text=await allText(api,'/api/tool',{thread_id:thread,tool_call_id:key},current,info);if(current()){view.body.replaceChildren();value(view.body,text);}
    }catch(e){if(current())view.body.replaceChildren(E('p','notice warning','工具信息不可读取：'+e.message));}
  }
  root.ConsoleDetails={render,tool,closeSource,value};
})(window);
