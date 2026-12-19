"""Create short/long screenshot pages from measured PCM trace data."""
import argparse
import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COLORS = {'mint':'#198573','blue':'#386db4','violet':'#7e62a6','gray':'#798894','amber':'#b57924','green':'#23885e'}

def esc(value):
    return html.escape(str(value))

def build(t, out):
    W=1560; X=220; R=1508; span=R-X; end=t['result']+.38
    x=lambda sec:X+sec/end*span
    f=lambda v:f'{v:.2f}'
    svg=[]
    overlay=[]
    def text(px,py,value,size=16,color='#243c48',weight=400,anchor='start'):
        svg.append(f'<text x="{px:.2f}" y="{py:.2f}" fill="{color}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{esc(value)}</text>')
    def rect(px,py,w,h,color,rx=5):
        svg.append(f'<rect x="{px:.2f}" y="{py:.2f}" width="{max(w,1.5):.2f}" height="{h}" rx="{rx}" fill="{color}"/>')
    def bar(a,b,y,label,color,h=23):
        rect(x(a),y,x(b)-x(a),h,color)
        # Execution labels are drawn above their bars with leader lines.
    case=t['case']; short=case=='short'; title='短命令' if short else '长命令'
    latency=t['result']-t['endpoint']; b=t['bReady']-t['endpoint']; pr=t['presenceReady']-t['bReady']; n=t['result']-t['presenceReady']
    rect(0,0,W,1800,'#f5f7fa',0)
    text(48,44,'ASR / AUDIO PIPELINE',13,'#60748a',600)
    text(48,88,f'{title} · 完整链路时间线',32,weight=700)
    text(48,120,f'Target {t["targetSeconds"]:.2f} 秒  ·  完整 Target 说话人判定  ·  Beam={t.get("beams",1)}  ·  单 NPU 实测',17,'#526575')
    for i,(name,value) in enumerate([('端点 → 结果',f'{latency:.3f} 秒'),('Target 分离收尾',f'{b:.3f} 秒'),('B 就绪后验证',f'{pr:.3f} 秒'),('识别与返回',f'{n:.3f} 秒')]):
        px=48+i*372;rect(px,143,348,76,'#ffffff',10);text(px+18,169,name,14,'#617385');text(px+18,201,value,26,weight=700)
    lanes={l['id']:l for l in t['lanes']}
    rows=[('输入音频','audio'),('PCM 波形','wave'),('DAE 取音范围','input'),('唤醒词检测','wake'),('注册音频分离 A','enroll_dae'),('注册参考提取','enroll_refs'),('Target 分离 B','target_dae'),('分离收尾 / 交接','target_finalize')]
    if lanes['target_prefix']['events']:rows.append(('Target 特征预计算','target_prefix'))
    rows += [('CPU 输入准备','target_prepare'),('Target 说话人验证','presence'),('Nano 语音识别','nano')]
    Y=302; H=64; bottom=Y+len(rows)*H
    rect(40,240,1480,bottom-240+15,'#fff',12)
    for sec in range(0,int(end)+1,2):
        svg.append(f'<line x1="{x(sec):.2f}" y1="278" x2="{x(sec):.2f}" y2="{bottom}" stroke="#e0e7ef"/>');text(x(sec),270,f'{sec}s',12,'#718291',anchor='middle')
    for i,(label,key) in enumerate(rows):
        y=Y+i*H
        if i%2==0:rect(48,y,1464,H,'#f6f8fb',0)
        subtitles={'audio':'绿色 Enroll / 蓝色 Target','enroll_dae':'KCE Cue → DAE','enroll_refs':'A → 三路参考 · 部分重叠','presence':'Persona → CAM++ → ReDimNet · 串行','nano':'Encoder → Prefill / Decode'}
        text(X-20,y+(19 if key in subtitles else 26),label,15,anchor='end')
        if key in subtitles:text(X-20,y+36,subtitles[key],9,'#738393',anchor='end')
        if key=='audio':
            for a,z,label,c in [(.25,t['wakeEnd'],'Enroll 注册','#198573'),(t['commandStart'],t['commandEnd'],'Target 命令','#386db4')]:
                bar(a,z,y+28,label,c)
                text(x(a)+3,y+19,label,14,c,600)
        elif key=='wave':
            mid=y+32
            svg.append(f'<line x1="{X}" y1="{mid}" x2="{R}" y2="{mid}" stroke="#cfdae4"/>')
            for j,v in enumerate(t['waveform']):
                sec=(j+.5)/len(t['waveform'])*t['audioEnd']; hh=min(17,v*30); c='#198573' if sec<t['commandStart'] else '#386db4'
                svg.append(f'<line x1="{x(sec):.2f}" y1="{mid-hh:.2f}" x2="{x(sec):.2f}" y2="{mid+hh:.2f}" stroke="{c}"/>')
        elif key=='input':
            for j,e in enumerate(lanes['target_dae']['events']):
                if e.get('audioStart') is not None:
                    yy=y+21+(j%2)*19;bar(e['audioStart'],e['audioEnd'],yy,'整段输入' if short else f'窗口 {j+1}', '#8cafd6',17)
                    text(x(e['audioStart'])+5,yy+13,'整段输入' if short else f'窗口 {j+1}',12,'#254e79',600)
        else:
            lane=lanes[key]
            events=lane['events']
            if key=='target_prefix':
                merged=[]
                for event in sorted(events,key=lambda e:e['start']):
                    if merged and event['start']<=merged[-1]['end']:
                        merged[-1]['end']=max(merged[-1]['end'],event['end'])
                    else:merged.append({'start':event['start'],'end':event['end'],'label':'特征预计算'})
                events=merged
            if key=='presence':
                # One block per model stage. Internal window calls remain in source traces.
                grouped={}
                for event in events:
                    name='Persona' if 'Persona' in event['label'] else ('CAM++' if 'CAM' in event['label'] else 'ReDimNet')
                    group=grouped.setdefault(name,dict(event,label=name))
                    group['start']=min(group['start'],event['start'])
                    group['end']=max(group['end'],event['end'])
                events=sorted(grouped.values(),key=lambda event:event['start'])
            callouts={}
            for e in events:
                label=e['label']
                if key=='target_dae':label=('DAE 提前分离' if short else label.replace('DAE ','')).replace(' · 尾窗',' / 尾窗')
                if key=='presence':label='Persona' if 'Persona' in label else ('CAM++' if 'CAM' in label else 'ReDimNet')
                yy=y+31
                if key=='enroll_refs':yy=y+27+e.get('slot',0)*17
                color=COLORS[lane['color']]
                if key=='presence':color={'Persona':'#bf9343','CAM++':'#b87923','ReDimNet':'#945a16'}[label]
                bar(e['start'],e['end'],yy,label,color,16 if key=='enroll_refs' else 23)
                if e['label']=='准备注册波形':continue
                if key=='target_finalize':label='拼接 / B 交接'
                if key=='target_prefix':label='声纹特征预计算'
                if key=='target_prepare':label='Presence 输入' if 'Presence' in label else 'Nano 输入'
                label=label.replace('ReDim 注册','ReDimNet 注册').replace('KCE 提取 Cue','KCE Cue').replace(' 注册','').replace('唤醒词 CTC','CTC').replace('Decode','Prefill / Decode')
                group=callouts.setdefault(label,{'start':e['start'],'end':e['end'],'color':color,'y':yy})
                group['end']=max(group['end'],e['end'])
            packed=[]
            for label,group in sorted(callouts.items(),key=lambda pair:pair[1]['start']):
                width=sum(7.5 if ord(ch)<128 else 14 for ch in label)+12
                center=x((group['start']+group['end'])/2)
                left=max(X+4,center-width/2)
                if packed:left=max(left,packed[-1]['left']+packed[-1]['width']+12)
                packed.append(dict(label=label,group=group,width=width,left=left,center=center))
            if packed:
                overflow=max(0,packed[-1]['left']+packed[-1]['width']-R+4)
                for item in packed:
                    left=item['left']-overflow; center=left+item['width']/2; group=item['group']
                    overlay.append(f'<path d="M {center:.2f} {y+21} L {item["center"]:.2f} {group["y"]+3}" fill="none" stroke="white" stroke-width="3.5"/><path d="M {center:.2f} {y+21} L {item["center"]:.2f} {group["y"]+3}" fill="none" stroke="{group["color"]}" stroke-width="1.3" marker-end="url(#stage-arrow)"/>')
                    text(center,y+17,item['label'],14,group['color'],600,'middle')

    # Each milestone gets its own line of text, so nearby events cannot collide.
    for j,(label,sec,c) in enumerate([('说完',t['speechEnd'],'#7a8797'),('VAD 端点',t['endpoint'],'#c66f37'),('完整 B',t['bReady'],'#386db4'),('判定完成',t['presenceReady'],'#b57924'),('结果返回',t['result'],'#23885e')]):
        svg.append(f'<line x1="{x(sec):.2f}" y1="280" x2="{x(sec):.2f}" y2="{bottom}" stroke="{c}" stroke-dasharray="4 5" opacity=".8"/>')
        py=bottom+43+j*23
        text(55,py,f'{label}  {sec:.2f}s',14,c,600)
        text(255,py,{'说完':'最后语音帧；之后进入静音确认','VAD 端点':'静音确认 0.70 秒结束，延迟从这里起算','完整 B':'全部 DAE 窗口及拼接完成','判定完成':'注册参考与完整 Target 的五分数融合完成','结果返回':'客户端收到识别文字'}[label],14,'#526575')
    y=bottom+183
    text(55,y,'端点后关键路径',17,weight=700)
    xx=255; available=1250
    for duration,label,c in [(b,'DAE 收尾',COLORS['blue']),(pr,'Presence 验证',COLORS['amber']),(n,'Nano + 返回',COLORS['green'])]:
        width=duration/latency*available;rect(xx,y-20,width-3,32,c);text(xx+width/2,y+2,f'{label}  {duration:.2f}s',14,'#fff',600,'middle');xx+=width
    text(55,y+48,'上方为实际执行区间；DAE 取音范围表示音频位置。注册参考来自 A，验证结合 A、完整 B 与 Raw。',14,'#526575')
    text(55,y+72,'注册侧：CAM++ 与 ReDimNet 提取参考可重叠，Persona 随后完成；Target 侧：三类模型依次验证，复用注册参考。',14,'#526575')
    text(55,y+96,'验证轨道按三类模型合并调用区间，内部多窗不再分格；五个融合分数由 CAM++ 三项、ReDimNet 一项、Persona 一项组成。',13,'#718291')
    text(55,y+120,'线段为 Host 阶段，包含等待与同步；端点后延迟不含 0.70 秒 VAD 等待。单次实测。',13,'#718291')
    height=y+144
    svg_text=f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{height}" viewBox="0 0 {W} {height}" style="font-family:Noto Sans CJK SC,Microsoft YaHei,sans-serif">'+'<defs><marker id="stage-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse"><path d="M 0 0 L 10 5 L 0 10 z" fill="#607080"/></marker></defs>'+''.join(svg)+'<g id="arrow-overlay" style="pointer-events:none">'+''.join(overlay)+'</g></svg>'
    (out/f'{case}.svg').write_text(svg_text)
    nav='<nav><a href="short.html">短命令</a><a href="long.html">长命令</a><button onclick="document.documentElement.requestFullscreen()">全屏截图</button><a href="'+case+'.svg" download>下载矢量图</a><a href="'+case+'.png" download>下载图片</a></nav>'
    player=f'<audio controls preload="metadata" src="{esc(t["audio"])}"></audio>'
    page=f'<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{title} · 完整 Target 时间线</title><style>body{{margin:0;background:#f5f7fa}}nav{{padding:12px 28px;display:flex;gap:20px;align-items:center;font:14px sans-serif}}nav a{{color:#386db4}}button{{border:1px solid #ccd6e2;background:white;padding:7px 14px;border-radius:6px}}svg{{display:block;width:100%;min-width:1100px;height:auto}}audio{{height:30px;margin-left:auto}}@media print{{nav{{display:none}}}}</style>{nav}{svg_text}<script>document.querySelector("nav").insertAdjacentHTML("beforeend",{json.dumps(player)});</script></html>'
    (out/f'{case}.html').write_text(page)
    return {'case':case,'session':t['session'],'source':t['source'],'presence_scope':t.get('presenceScope'),'beams':t.get('beams'),'endpoint_to_result':latency,'parts':[b,pr,n]}

def render_png(path):
    """Rasterize the same SVG displayed on the page using local librsvg/Cairo."""
    import ctypes as c
    import ctypes.util
    import re
    r=c.CDLL(ctypes.util.find_library('rsvg-2'))
    cairo=c.CDLL(ctypes.util.find_library('cairo'))
    g=c.CDLL(ctypes.util.find_library('gobject-2.0'))
    r.rsvg_handle_new_from_file.argtypes=[c.c_char_p,c.c_void_p]
    r.rsvg_handle_new_from_file.restype=c.c_void_p
    r.rsvg_handle_render_cairo.argtypes=[c.c_void_p,c.c_void_p]
    r.rsvg_handle_render_cairo.restype=c.c_int
    specs=[('cairo_image_surface_create',[c.c_int,c.c_int,c.c_int],c.c_void_p),
           ('cairo_create',[c.c_void_p],c.c_void_p),
           ('cairo_surface_write_to_png',[c.c_void_p,c.c_char_p],c.c_int),
           ('cairo_destroy',[c.c_void_p],None),('cairo_surface_destroy',[c.c_void_p],None)]
    for name,args,rest in specs:
        fn=getattr(cairo,name);fn.argtypes=args;fn.restype=rest
    g.g_object_unref.argtypes=[c.c_void_p]
    w,h=map(int,re.search(r'width="(\d+)" height="(\d+)"',path.read_text()).groups())
    handle=r.rsvg_handle_new_from_file(str(path.resolve()).encode(),None)
    if not handle:raise RuntimeError('SVG load failed')
    surface=cairo.cairo_image_surface_create(0,w,h);ctx=cairo.cairo_create(surface)
    try:
        if not r.rsvg_handle_render_cairo(handle,ctx):raise RuntimeError('SVG render failed')
        if cairo.cairo_surface_write_to_png(surface,str(path.with_suffix('.png').resolve()).encode()):
            raise RuntimeError('PNG write failed')
    finally:
        cairo.cairo_destroy(ctx);cairo.cairo_surface_destroy(surface);g.g_object_unref(handle)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--data',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);a=parser.parse_args()
    data=json.loads(a.data.read_text().split('=',1)[1].strip().removesuffix(';'))
    a.output.mkdir(parents=True,exist_ok=True)
    metadata=[]
    for case in ('short','long'):
        t=next(t for t in reversed(data) if t['case']==case)
        assert t.get('presenceScope')!='first_window'
        metadata.append(build(t,a.output))
        render_png(a.output/f'{case}.svg')
    (a.output/'screenshots.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2))
    print(json.dumps(metadata,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
