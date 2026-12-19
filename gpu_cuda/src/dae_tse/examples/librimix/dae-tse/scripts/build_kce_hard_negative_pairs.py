#!/usr/bin/env python3
"""Build compact KCE fine-tuning pairs with bounded-memory streaming sampling."""
import argparse, json, random
from collections import defaultdict
from pathlib import Path

def stream(path):
    with Path(path).open(encoding='utf-8') as f:
        for line in f:
            if line.strip(): yield json.loads(line)

def flat(x):
    if isinstance(x,list):
        out=[]
        for y in x: out.extend(flat(y))
        return out
    return [int(x)]

def phones(item): return flat(item.get('phn_label', []))
_PHONE_SET={}
def pset(item):
    k=id(item)
    if k not in _PHONE_SET: _PHONE_SET[k]=set(phones(item))
    return _PHONE_SET[k]
def overlap(a,b):
    A,B=pset(a),pset(b)
    return len(A&B)/max(1,len(A|B))

def different_speaker_candidates(pool, target, rng, count):
    """Sample candidates without scanning the whole pool for every target."""
    ts=str(target.get('speaker')); tw=target.get('wav')
    candidates=[]
    for _ in range(max(32, count * 8)):
        x=pool[rng.randrange(len(pool))]
        if str(x.get('speaker')) != ts and x.get('wav') != tw:
            candidates.append(x)
    if not candidates:
        candidates=[x for x in pool if str(x.get('speaker')) != ts and x.get('wav') != tw][:count]
    return candidates[:count] if len(candidates) >= count else candidates

def balanced_stream(path,n,rng):
    counts=defaultdict(int)
    for x in stream(path): counts[str(x.get('speaker'))]+=1
    speakers=list(counts); rng.shuffle(speakers)
    base,extra=divmod(n,len(speakers)); quota={s:base+(i<extra) for i,s in enumerate(speakers)}
    selected=defaultdict(list); seen=defaultdict(int)
    for x in stream(path):
        s=str(x.get('speaker')); q=quota.get(s,0)
        if not q: continue
        seen[s]+=1; bucket=selected[s]
        if len(bucket)<q: bucket.append(x)
        else:
            j=rng.randrange(seen[s])
            if j<q: bucket[j]=x
    out=[x for s in speakers for x in selected[s]]
    if len(out)<n:
        used={x.get('wav') for x in out}; need=n-len(out)
        # A small third streaming pass fills quotas when some speakers have
        # fewer utterances than the nominal balanced quota.
        for x in stream(path):
            if need<=0: break
            if x.get('wav') not in used:
                out.append(x); used.add(x.get('wav')); need-=1
    rng.shuffle(out); return out

def keyword(item,rng,lang):
    p=phones(item)
    if not p: return []
    if lang=='zh':
        n=min(rng.randint(4,10),len(p)); st=rng.randrange(max(1,len(p)-n+1)); return p[st:st+n]
    groups=item.get('phn_label',[])
    if groups and isinstance(groups[0],list) and len(groups)>1:
        gs=[flat(x) for x in groups]; n=min(rng.randint(2,6),len(gs)); st=rng.randrange(max(1,len(gs)-n+1)); return [q for g in gs[st:st+n] for q in g]
    n=min(rng.randint(4,10),len(p)); st=rng.randrange(max(1,len(p)-n+1)); return p[st:st+n]

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--out',type=Path,default=Path('kce_hard_negative_finetune_data')); ap.add_argument('--zh_n',type=int,default=100000); ap.add_argument('--en_n',type=int,default=25000); ap.add_argument('--seed',type=int,default=20260827); ap.add_argument('--candidates',type=int,default=1); a=ap.parse_args(); a.out.mkdir(parents=True,exist_ok=True); rng=random.Random(a.seed)
    zh_path='kce_hard_negative_finetune_data/_subset/zh_200k.jsonl'; en_path='kce_hard_negative_finetune_data/_subset/en_25k.jsonl'
    zh=balanced_stream(zh_path,a.zh_n,rng); en=balanced_stream(en_path,a.en_n,rng); targets=[('zh',x) for x in zh]+[('en',x) for x in en]
    if len(zh)<a.zh_n or len(en)<a.en_n: raise RuntimeError(f'insufficient targets zh={len(zh)} en={len(en)}')
    pools={'zh':zh,'en':en}; pairs=[]
    for lang,t in targets:
        q=keyword(t,rng,lang); sample=different_speaker_candidates(pools[lang],t,rng,max(2,a.candidates)); hard=max(sample,key=lambda x: overlap(t,x)); random_neg=rng.choice(sample)
        base={'target_wav':t['wav'],'target_speaker':t.get('speaker'),'target_text':t.get('text',''),'language':lang,'keyword_phn':q}
        pairs.extend(dict(base,interferer_wav=neg['wav'],interferer_speaker=neg.get('speaker'),interferer_text=neg.get('text',''),negative_type=kind,phoneme_jaccard=overlap(t,neg)) for kind,neg in [('hard',hard),('random',random_neg)])
    rng.shuffle(pairs); cut=max(1,int(len(pairs)*.95)); train,valid=pairs[:cut],pairs[cut:]
    for name,data in [('train',train),('valid',valid)]:
        with (a.out/f'{name}.jsonl').open('w',encoding='utf-8') as f:
            for i,x in enumerate(data): f.write(json.dumps(dict(x,pair_id=f'{name}_{i:07d}'),ensure_ascii=False)+'\n')
    summary={'target_zh':a.zh_n,'target_en':a.en_n,'pairs_total':len(pairs),'train_pairs':len(train),'valid_pairs':len(valid),'hard_pairs':sum(x['negative_type']=='hard' for x in pairs),'random_pairs':sum(x['negative_type']=='random' for x in pairs),'hard_selection':f'phoneme Jaccard among {a.candidates} different-speaker candidates','source_zh':zh_path+' (new_data)','source_en':en_path}
    (a.out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8'); print(json.dumps(summary,ensure_ascii=False,indent=2))
if __name__=='__main__': main()
