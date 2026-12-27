"""Loopback-only review UI. No synthesis or credential handling in the browser."""
from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import urlparse, unquote

from . import audition

PAGE = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>有声剧试听工作台</title><style>
body{font:16px system-ui,sans-serif;background:#f4f6fa;color:#17253b;margin:0}header,main{max-width:1100px;margin:auto;padding:24px}
header{position:sticky;top:0;background:#f4f6faf5;z-index:2;border-bottom:1px solid #dce1eb}h1{font-size:25px;margin:0 0 12px}h2{font-size:20px}
.line,.intro{background:white;border:1px solid #dce1eb;border-radius:12px;padding:18px;margin:0 0 20px}.group{border-top:1px solid #dce1eb;margin-top:14px;padding-top:12px}
.take{display:flex;gap:12px;align-items:center;flex-wrap:wrap;padding:12px 0}.take.chosen{background:#e8f3ff}.take audio{max-width:100%;height:36px}
button,select{font:inherit;padding:7px 12px;border-radius:7px;border:1px solid #aab6c8;background:white;cursor:pointer}button.primary{background:#235ddd;color:white;border:0}button:disabled{opacity:.45;cursor:default}
small,.muted{color:#55677e}#message{white-space:pre-wrap;color:#a43818}label{margin-right:12px}details{padding:8px 0}p{line-height:1.6}.ratings{display:flex;flex-wrap:wrap;gap:8px}.ratings label{font-size:13px}.ratings select{padding:4px}
</style><header><h1 id="title">有声剧试听工作台</h1>
<label><input id="blind" type="checkbox" checked>隐藏后端与参数标签</label><button id="refresh">刷新</button>
<p id="progress"></p><div id="exports"></div><p id="message" role="status"></p></header><main>
<div class="intro">先听同一角色的相邻台词，再比较同句候选。按声音身份、情绪贴合、自然度和衔接分别评分。
选择满意的候选并锁定；全部片段锁定后可导出。隐藏标签只用于减少预期影响，不代表严格双盲实验。
<p>不同后端使用不同音色，比较结果反映整体方案。预览使用第一份成功的演绎候选，未经人工验收。</p></div>
<div id="lines"></div></main><script>
let state;
const $=id=>document.getElementById(id);
function el(tag,text,cls){const x=document.createElement(tag);if(text!==undefined)x.textContent=text;if(cls)x.className=cls;return x;}
async function api(path,body){const r=await fetch(path,body?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}:{});const d=await r.json();if(!r.ok)throw Error(d.error||r.status);return d;}
function error(e){$('message').textContent=e.message;}
async function update(){try{state=await api('/api/session');draw();}catch(e){error(e);}}
async function change(path,body){try{$('message').textContent='正在保存…';await api(path,body);$('message').textContent='已保存';await update();}catch(e){error(e);}}
function draw(){
 $('title').textContent=state.title+' · 试听工作台';
 const done=state.candidates.filter(c=>c.status==='complete').length;
 $('progress').textContent=`${state.plan.length} 个片段 · ${done}/${state.candidates.length} 份候选可听 · ${Object.values(state.selections).filter(s=>s.locked).length} 句已锁定`;
 $('exports').replaceChildren();const backends=Object.keys(state.voices);
 backends.forEach((b,bi)=>{const name=$('blind').checked?'方案 '+(bi+1):b;
  const wrap=el('span');['preview','selected'].forEach(kind=>{const btn=el('button',name+(kind==='preview'?' 未验收预览':' 导出已锁定版'));
   btn.onclick=async()=>{try{const d=await api('/api/export',{backend:b,preview:kind==='preview'});const a=el('a',' 下载音频');a.href=d.url;a.download='';wrap.append(a);$('message').textContent=kind==='preview'?'这是未验收预览。':'已导出全部锁定片段。';}catch(e){error(e);}};wrap.append(btn);});$('exports').append(wrap);});
 $('lines').replaceChildren();
 for(const row of state.plan){const card=el('section',undefined,'line');card.append(el('h2',`${row.index} · ${row.speaker}`),el('p',row.text));
  const d=el('details'),s=el('summary','查看表演依据');d.append(s,el('p',[row.intention,row.delivery,row.reason].filter(Boolean).join(' / ')));card.append(d);
  for(const [bi,b] of backends.entries()){
   const group=el('div',undefined,'group');const name=$('blind').checked?'方案 '+(bi+1):b;
   const selection=state.selections[b+':'+row.index];group.append(el('strong',name+(selection?.locked?' · 已锁定':'')));
   if(selection?.locked){const u=el('button','解锁该句');u.onclick=()=>change('/api/unlock',{backend:b,index:row.index});group.append(u);}
   const cs=state.candidates.filter(c=>c.backend===b&&c.index===row.index).sort((a,b)=>a.id.localeCompare(b.id));
   if(!cs.length)group.append(el('p','等待配置该方案的角色音色。','muted'));
   cs.forEach((c,n)=>{const t=el('div',undefined,'take'+(selection?.candidate_id===c.id?' chosen':''));
    t.append(el('span',$('blind').checked?'候选 '+(n+1):`${c.mode} / ${c.take}`));
    if(c.status!=='complete'){t.append(el('small',c.status==='failed'?'生成失败':c.status==='generating'?'正在生成':'待生成'));group.append(t);return;}
    const audio=el('audio');audio.controls=true;audio.preload='none';audio.src='/'+c.audio;t.append(audio);
    const ratings=el('div',undefined,'ratings'),inputs={};
    for(const [key,name] of [['identity','声音身份'],['emotion','情绪贴合'],['naturalness','自然度'],['continuity','衔接']]){
     const label=el('label',name+' '),input=el('select');input.append(el('option','未评分'));
     for(let i=1;i<=5;i++){const opt=el('option',String(i));opt.value=i;input.append(opt);}input.value=selection?.candidate_id===c.id&&selection.ratings[key]?selection.ratings[key]:'未评分';label.append(input);ratings.append(label);inputs[key]=input;
    }t.append(ratings);
    for(const [locked,name] of [[false,'选择'],[true,'选择并锁定']]){const button=el('button',name,locked?'primary':'');button.disabled=!!selection?.locked;
     button.onclick=()=>{const r={};for(const [k,v] of Object.entries(inputs))if(v.value!=='未评分')r[k]=Number(v.value);change('/api/select',{candidate_id:c.id,locked,ratings:r,revision:state.revision});};t.append(button);}
    if(!$('blind').checked&&c.request.unsupported_controls.length)t.append(el('small','未直接支持：'+c.request.unsupported_controls.join('、')));
    group.append(t);
   });card.append(group);
  }$('lines').append(card);
 }
}
$('refresh').onclick=update;$('blind').onchange=()=>state&&draw();update();
</script></html>'''


def serve(folder, port=8765):
    folder = Path(folder).resolve()
    audition.read(folder)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, status, data, mime='application/json; charset=utf-8'):
            raw = json.dumps(data,ensure_ascii=False).encode() if isinstance(data,dict) else data
            self.send_response(status)
            self.send_header('Content-Type',mime)
            self.send_header('Content-Length',str(len(raw)))
            self.send_header('Cache-Control','no-store')
            self.send_header('X-Content-Type-Options','nosniff')
            self.end_headers()
            self.wfile.write(raw)

        def trusted(self):
            port = self.server.server_port
            allowed = {f'127.0.0.1:{port}', f'localhost:{port}'}
            host = self.headers.get('Host','')
            return host in allowed and self.headers.get('Origin',f'http://{host}') == f'http://{host}'

        def do_GET(self):
            if not self.trusted():
                return self.reply(403,{'error':'仅允许本机访问'})
            path = unquote(urlparse(self.path).path)
            try:
                if path == '/':
                    return self.reply(200,PAGE.encode(),'text/html; charset=utf-8')
                if path == '/api/session':
                    return self.reply(200,audition.read(folder))
                if path.startswith('/audio/'):
                    data = audition.read(folder)
                    c = next(c for c in data['candidates'] if '/'+c['audio']==path and c['status']=='complete')
                    audio = audition.audio_path(folder,c['audio'])
                    return self.reply(200,audio.read_bytes(),'audio/wav')
                allowed = {f'/{b}.{suffix}.wav' for b in ('minimax','doubao') for suffix in ('preview-unreviewed','selected')}
                if path in allowed:
                    return self.reply(200,(folder/path[1:]).read_bytes(),'audio/wav')
                return self.reply(404,{'error':'未找到文件'})
            except (OSError, ValueError, StopIteration):
                return self.reply(404,{'error':'文件不可用'})

        def do_POST(self):
            if not self.trusted() or self.headers.get('Content-Type') != 'application/json':
                return self.reply(403,{'error':'请求来源无效'})
            try:
                size = int(self.headers.get('Content-Length','0'))
                if not 0 < size <= 65536:
                    raise ValueError('请求大小无效')
                obj = json.loads(self.rfile.read(size))
                if self.path == '/api/select':
                    audition.select(folder,obj['candidate_id'],locked=obj.get('locked',False),
                                    ratings=obj.get('ratings'),expected_revision=obj['revision'])
                elif self.path == '/api/unlock':
                    audition.unlock(folder,obj['backend'],int(obj['index']))
                elif self.path == '/api/export':
                    if type(obj.get('preview',False)) is not bool:
                        raise ValueError('preview must be boolean')
                    output = audition.export(folder,obj['backend'],preview=obj.get('preview',False))
                    return self.reply(200,{'url':'/'+Path(output).name})
                else:
                    return self.reply(404,{'error':'未知操作'})
                self.reply(200,{'ok':True})
            except (ValueError, KeyError, TypeError, OSError, RuntimeError) as exc:
                self.reply(400,{'error':str(exc)})

    server = HTTPServer(('127.0.0.1',port),Handler)
    print(f'试听工作台：http://127.0.0.1:{server.server_port}',flush=True)
    try:
        server.serve_forever()
    finally:
        server.server_close()
