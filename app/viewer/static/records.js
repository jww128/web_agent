(function(root){
  'use strict';
  function E(tag,cls,text){const n=document.createElement(tag);if(cls)n.className=cls;if(text!==undefined)n.textContent=String(text);return n;}
  function section(title){const n=E('section','raw-section');n.append(E('h3','',title));return n;}
  const reasons={not_observed:'未观察到响应',not_buffered:'响应未缓存，未主动读取流',not_json:'不是完整 JSON',too_large:'超过观测读取上限',http_error:'HTTP 非成功状态，错误正文按既有边界未保存',missing:'快照未采集',pending:'等待返回',incomplete:'部分记录缺失'};
  async function complete(api,route,params,valid,first){
    let page=first||await api(route,{...params,offset:0}),text='',offset=0;
    while(valid()){
      text+=page.text;
      if(page.next_offset===null)return text;
      if(!Number.isInteger(page.next_offset)||page.next_offset<=offset)throw Error('分页位置无效，记录未完整加载');
      offset=page.next_offset;page=await api(route,{...params,offset});
    }
    return null;
  }
  function create(host,api,valid){
    const entries=new Map();
    function accept(items){
      for(const item of items){
        const key=item.event_id||item.call_id;if(entries.has(key))continue;
        const node=E('article','raw-record'),heading=E('h2','',root.ConsoleModel.time(item.created_at)+' · '+(item.stage||'模型调用')),
          status=E('span','pill','等待记录'),request=section('1 · 完整发送上下文'),response=section('2 · 模型返回'),tools=section('3 · 本次工具调用结果');
        node.append(heading,status,request,response,tools);host.append(node);
        const entry={item,node,status,request,response,tools,bodies:new Map(),results:new Map(),toolsDone:false,finished:false};
        entries.set(key,entry);
        if(item.unavailable){status.textContent='记录不可读取';for(const n of [request,response,tools])n.append(E('p','notice warning','该调用记录缺失或损坏，内容保持未知。'));}
      }
    }
    async function raw(entry,part,d){
      const section=part==='request'?entry.request:entry.response;
      const params={thread_id:d.thread_id,call_id:d.call_id,part,attempt:1};
      let first=await api('/api/raw',params);if(!valid())return;
      for(const attempt of first.attempts){
        const key=part+':'+attempt;
        let body=entry.bodies.get(key);
        if(body?.settled)continue;
        const page=attempt===1?first:await api('/api/raw',{...params,attempt});if(!valid())return;
        if(!body){body={caption:E('p','source-caption'),pre:E('pre','raw-json'),settled:false};entry.bodies.set(key,body);section.append(body.caption,body.pre);}
        body.caption.textContent='尝试 '+attempt+' · '+(page.source==='http_json'?'实际 HTTP JSON（按既有规则过滤）':page.source==='demo'?'合成演示 JSON':page.source==='model_projection'?'已保存模型响应，未采集原始 HTTP JSON':'仅组装层记录，未采集原始 HTTP JSON')+(page.redacted?' · 含字段过滤':'');
        if(page.capture_state&&page.capture_state!=='captured'&&reasons[page.capture_state])body.caption.textContent+=' · '+reasons[page.capture_state];
        if(page.state==='captured'||page.state==='incomplete'){
          const text=await complete(api,'/api/raw',{...params,attempt},valid,page);if(!valid())return;
          body.pre.textContent=text;
          body.settled=page.state==='captured'&&(page.source==='http_json'||page.source==='demo'||!!d.finish);
          if(page.state==='incomplete')body.caption.textContent+=' · 内容不完整';
          if(part==='response'){
            let message;
            try{const payload=JSON.parse(text);message=payload.choices?.[0]?.message?{data:payload.choices[0].message}:payload.data?payload:undefined;}catch{}
            const state=root.ConsoleModel.returnState(d,message);
            entry.status.textContent=state.label;
            if(!body.state){body.state=E('p','notice');section.insertBefore?section.insertBefore(body.state,body.pre):section.append(body.state);}
            body.state.textContent=state.message||'';body.state.hidden=!state.message;
          }
        }else{
          body.pre.textContent=reasons[page.state]||'原始记录不可读取。';
          body.settled=!!d.finish&&page.state!=='pending';
        }
      }
    }
    async function toolResults(entry,d){
      if(entry.toolsDone)return;
      let offset=0,count=0,done=true;
      if(!entry.toolNotice){entry.toolNotice=E('p','muted','等待工具结果');entry.tools.append(entry.toolNotice);}
      while(valid()){
        const page=await api('/api/call-tools',{thread_id:d.thread_id,call_id:d.call_id,offset});if(!valid())return;
        for(const item of page.items){
          count++;const key=item.index===undefined?item.tool_call_id:item.index;
          if(entry.results.has(key))continue;
          if(!item.result?.available){done=false;continue;}
          const params={thread_id:d.thread_id,call_id:d.call_id,index:item.index||0};
          const result=await api('/api/raw-tool',params);if(!valid())return;
          if(!result.available){done=false;continue;}
          const text=await complete(api,'/api/raw-tool',params,valid,result);if(!valid())return;
          const body=E('div','raw-tool');body.append(E('h4','',item.name+' · '+item.tool_call_id),E('pre','raw-json',text));entry.tools.append(body);entry.results.set(key,body);
        }
        if(page.next_offset===null){if(page.state==='pending')done=false;break;}
        if(page.next_offset<=offset)throw Error('工具分页位置无效');offset=page.next_offset;
      }
      entry.toolNotice.textContent=count?(done?'本次已记录的工具结果均已加载。':'仍有工具结果未记录或无法精确关联，保持未知。'):(d.finish?'本次没有已记录的有效工具调用。':'等待模型返回。');
      entry.toolsDone=done&&!!d.finish;
    }
    async function refresh(){
      for(const entry of entries.values()){
        if(!valid())return;
        if(entry.item.unavailable)continue;
        if(entry.finished&&entry.toolsDone)continue;
        try{
          const d=await api('/api/call',{thread_id:entry.thread,call_id:entry.item.call_id});if(!valid())return;
          entry.status.textContent=root.ConsoleModel.returnState(d).label;
          let incomplete=false;
          entry.errors=entry.errors||new Map();
          for(const part of ['request','response','tools']){
            try{
              if(part==='tools')await toolResults(entry,d);else await raw(entry,part,d);
              if(entry.errors.has(part)){entry.errors.get(part).remove();entry.errors.delete(part);}
            }catch(e){
              incomplete=true;
              if(!entry.errors.has(part)){const notice=E('p','notice warning');entry[part].append(notice);entry.errors.set(part,notice);}
              entry.errors.get(part).textContent='本部分未加载完整：'+e.message;
            }
            if(!valid())return;
          }
          entry.finished=!!d.finish;
          if(entry.finished&&entry.bodies.has('response:1')&&entry.bodies.get('response:1').state){
            // Preserve the more precise empty/truncated status after a tool-only refresh.
            const text=entry.bodies.get('response:1').pre.textContent;
            try{const payload=JSON.parse(text),message=payload.choices?.[0]?.message?{data:payload.choices[0].message}:payload.data?payload:undefined;entry.status.textContent=root.ConsoleModel.returnState(d,message).label;}catch{}
          }
          if(incomplete){entry.status.textContent='记录未加载完整';entry.finished=false;}
        }catch(e){if(valid()){entry.status.textContent='记录未加载完整';entry.node.append(E('p','notice warning',e.message));}}
      }
    }
    return {accept:(items,thread)=>{accept(items);for(const entry of entries.values())entry.thread=thread;},refresh,count:()=>entries.size};
  }
  root.ConsoleRecords={create};
})(window);
