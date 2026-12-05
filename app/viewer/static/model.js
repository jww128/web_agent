(function (root) {
  'use strict';
  const hidden = new Set(['message_snapshot', 'system_message', 'user_message', 'assistant_message', 'state_change', 'model_link']);
  const labels = {
    request_preflight:'请求预算检查',context_window_prepared:'上下文窗口准备',run_started:'开始一次运行',node_started:'节点开始',node_finished:'节点完成',node_failed:'节点异常',model_call_started:'模型请求',model_call_finished:'模型返回',tool_call:'工具调用声明',tool_result:'工具结果',tool_started:'工具分派开始',tool_returned:'工具已返回',tool_reused:'复用已有结果',tool_failed:'工具执行异常',checkpoint:'恢复点已提交',context_compression:'上下文压缩',rag_query_started:'知识查询开始',rag_query_finished:'知识查询完成',rag_selection:'知识选择',rag_prepared:'知识准备完成',rollback_prepared:'回退准备完成',round_snapshot:'轮末快照'
  }
  ;
  const sources = {
    system_prefix:'系统前缀',task_prefix:'任务前缀',active_window:'活跃窗口',summary:'历史摘要',knowledge:'知识注入',branch_handoff:'分支资料',caller:'调用方组装'
  }
  ;
  function category(event){
    let kind=event.kind;
    if(kind.startsWith('model_'))return 'model';
    if(kind.startsWith('tool_'))return 'tool';
    if(kind.startsWith('node_')||kind==='run_started')return 'node';
    if(/context|summary|rollback|rag_|snapshot/.test(kind))return 'context';
    return 'other';
  }
  function indexes(events){
    const nodes=new Map(),tools=new Map();
    for(const event of events){
      if(event.metadata?.node&&event.node_execution_id)nodes.set(event.node_execution_id,event.metadata.node);
      if(event.tool_call_id&&event.node_execution_id)tools.set(event.tool_call_id,event.node_execution_id);
    }
    return {
      nodes,tools
    }
    ;
  }
  function nodeFor(event,index){
    const id=event.node_execution_id||index.tools.get(event.metadata?.tool_call_id);
    return event.metadata?.node||index.nodes.get(id)||null;
  }
  function visible(events,{
    kind='all',search='',node=null
  }
  ={
  }
  ){
    const index=indexes(events);
    const tools=new Set(),rows=[];
    for(const event of events){
      if(event.kind==='model_call_started'){rows.push(event);continue;}
      if(!event.kind.startsWith('tool_'))continue;
      const key=event.tool_call_id||event.metadata?.tool_call_id;
      if(!key||tools.has(key))continue;
      // One row per tool occurrence; later execution/result records update its detail.
      tools.add(key);rows.push(event);
    }
    return rows.filter(event=>(kind==='all'||category(event)===kind)&&(!search||JSON.stringify(event).toLowerCase().includes(search.toLowerCase())));
  }
  function title(event){
    if(event.kind==='model_call_started')return '上下文发送'+(event.metadata?.stage?' · '+event.metadata.stage:'');
    if(event.kind.startsWith('tool_'))return '工具调用'+(event.metadata?.tool_name?' · '+event.metadata.tool_name:'');
    return labels[event.kind]||event.kind;
  }
  function compare(left,right){
    const count=Math.max(left.messages.length,right.messages.length);
    return Array.from({
      length:count
    }
    ,(_,i)=>{
      const a=left.messages[i],b=right.messages[i];
      if(a?.state==='missing'||b?.state==='missing')return {
        index:i,same:false,state:'unknown'
      }
      ;
      const same=!!a&&!!b&&a.role===b.role&&(a.content_hash&&b.content_hash?a.content_hash===b.content_hash:a.text===b.text);
      return {
        index:i,same,state:same?'same':'different'
      }
      ;
    }
    );
  }
  function duration(value){
    if(value===null||value===undefined)return '—';
    return value>=1000?(value/1000).toFixed(2)+' s':Math.round(value)+' ms';
  }
  function time(value){
    const date=new Date(value);
    return Number.isNaN(date.valueOf())?'—':date.toLocaleTimeString('zh-CN',{
      hour12:false
    }
    );
  }
  function hasBody(content){
    if(typeof content==='string')return !!content.trim();
    if(Array.isArray(content))return content.some(item=>typeof item==='string'?!!item.trim():item?.type==='text'?!!item.text?.trim():!!item);
    return !!content;
  }
  function returnState(detail,response){
    const finish=detail.finish;
    if(!finish)return {label:'等待返回'};
    if(finish.status==='failed')return {label:'调用失败'};
    if(finish.status==='cancelled')return {label:'已中断'};
    const limited=['length','max_tokens','max_output_tokens'].includes(finish.finish_reason);
    const body=response===undefined?null:hasBody(response.data?.content),calls=response?.data?.tool_calls||[];
    if(limited)return {label:'已达输出上限',kind:'warning',message:body?'输出达到上限，下面的返回正文可能不完整。':'输出达到上限，本次没有可展示的正文。已记录的输出 Token 用量不代表正文已经生成。'};
    if(response===undefined)return {label:'已返回'};
    if(body)return {label:'已返回'};
    if(calls.length)return {label:'已返回工具调用',message:'本次返回了工具调用，没有额外正文；参数和结果见下方。'};
    if(finish.invalid_tool_call_count>0)return {label:'返回格式异常',kind:'warning',message:'本次没有可展示的正文，且存在未通过解析的工具调用；没有有效工具调用可供展示。'};
    if(finish.finish_reason==='content_filter')return {label:'返回受限',kind:'warning',message:'本次返回被提供方限制，没有可展示的正文或有效工具调用。'};
    const reached=Number.isFinite(detail.start?.max_output)&&detail.start.max_output>0&&Number.isFinite(finish.usage?.output_tokens)&&finish.usage.output_tokens>=detail.start.max_output;
    const reason=finish.finish_reason==='stop'?'提供方标记为正常结束。':finish.finish_reason?'已记录其他结束原因。':'结束原因未提供。';
    return {label:'空返回',kind:'warning',message:'本次调用已结束，但没有可展示的正文或有效工具调用。'+reason+(reached?' 输出用量已达到配置上限，但记录不足以确认是否截断。':'')};
  }
  const api={
    category,indexes,nodeFor,visible,title,compare,duration,time,sources,labels,hasBody,returnState
  }
  ;
  root.ConsoleModel=api;
  if(typeof module!=='undefined')module.exports=api;
}
)(typeof window!=='undefined'?window:globalThis);
