"""Serial single-request latency benchmark on a fixed duration-stratified sample."""
import argparse
import json
from pathlib import Path
import statistics
import time

from infer_torch_npu import NanoNpuRecognizer,ROOT


def percentile(values,p):
    values=sorted(values)
    index=(len(values)-1)*p
    low=int(index);high=min(low+1,len(values)-1)
    return values[low]*(high-index)+values[high]*(index-low) if high!=low else values[low]


def summarize(records):
    summary={}
    for beams in [1,4]:
        rows=[r for r in records if r['num_beams']==beams and 'seconds' in r]
        if not rows:continue
        times=[r['seconds'] for r in rows]
        audio_total=sum(r['audio_seconds'] for r in rows)
        summary[str(beams)]=dict(count=len(rows),mean_seconds=statistics.mean(times),
            median_seconds=statistics.median(times),p95_seconds=percentile(times,.95),
            min_seconds=min(times),max_seconds=max(times),total_inference_seconds=sum(times),
            total_audio_seconds=audio_total,aggregate_rtf=sum(times)/audio_total,
            mean_sample_rtf=statistics.mean(r['seconds']/r['audio_seconds'] for r in rows),
            om_samples=sum(r['encoder_backend']=='om64' for r in rows),
            truncated_samples=sum(r['truncated'] for r in rows))
    paired={}
    for row in records:
        if 'ids' in row:paired.setdefault(str(row['sample_id']),{})[row['num_beams']]=row
    pairs=[pair for pair in paired.values() if 1 in pair and 4 in pair]
    summary['pairs']=dict(count=len(pairs),same_text=sum(p[1]['text']==p[4]['text'] for p in pairs),
        different_text=sum(p[1]['text']!=p[4]['text'] for p in pairs))
    return summary


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--manifest',type=Path,default=ROOT/'datasetA_sample100/manifest.json')
    parser.add_argument('--output',type=Path,default=ROOT/'dataset100_results.json')
    a=parser.parse_args()
    import torch
    manifest=json.loads(a.manifest.read_text())
    start=time.perf_counter()
    rec=NanoNpuRecognizer(prepack_encoder=True,fused_rms=True,encoder_backend='auto',num_beams=4,beam_backend='shared')
    load_seconds=time.perf_counter()-start
    records=[];warmups=[]
    def save():
        report=dict(dataset=manifest,load_seconds=load_seconds,warmups=warmups,records=records,
            summary=summarize(records),method='One process, resident model, serial batch=1; alternate beam order per input. Full audio-to-text latency, no quantization. Loading and explicit warmups excluded; runtime work on previously unseen shapes remains included. Base Nano on F210 command WAVs, no speaker separation or F210 LoRA; reference labels are not a standalone-Nano CER claim.')
        temp=a.output.with_suffix('.tmp');temp.write_text(json.dumps(report,ensure_ascii=False,indent=2));temp.replace(a.output)
    try:
        # Warm both beam paths with a short, median and long representative.
        ordered=sorted(manifest['samples'],key=lambda r:r['seconds'])
        for sample in [ordered[0],ordered[len(ordered)//2],ordered[-1]]:
            for beams in [1,4]:
                torch.manual_seed(20260904)
                row=rec.transcribe(sample['path'],num_beams=beams)
                row.update(sample_id=sample['id'],audio_seconds=sample['seconds'])
                warmups.append(row);print('warmup',json.dumps(row,ensure_ascii=False),flush=True)
        save()
        for index,sample in enumerate(manifest['samples']):
            for beams in ([1,4] if index%2==0 else [4,1]):
                torch.manual_seed(20260904)
                try:
                    row=rec.transcribe(sample['path'],num_beams=beams)
                    row.update(sample_id=sample['id'],audio=sample['audio'],audio_seconds=sample['seconds'],
                        duration_stratum=sample['duration_stratum'],reference_text=sample['text'])
                except Exception as e:
                    row=dict(sample_id=sample['id'],audio=sample['audio'],num_beams=beams,
                        audio_seconds=sample['seconds'],error=str(e))
                records.append(row);save()
                print(f'{index+1}/{len(manifest["samples"])}',json.dumps(row,ensure_ascii=False),flush=True)
        print(json.dumps(summarize(records),ensure_ascii=False,indent=2),flush=True)
    finally:rec.close()

if __name__=='__main__':main()
