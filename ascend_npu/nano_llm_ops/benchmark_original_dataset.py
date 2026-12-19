"""Original Nano text-only beam=1 latency on the existing fixed 100 samples."""
import json
import statistics
import time
import traceback
from infer_torch_npu import NanoNpuRecognizer, ROOT
from benchmark_dataset import percentile


def main():
    import torch
    import torch_npu
    from tsasr_f210.npu_ops import NpuLinear
    output = ROOT / 'original_dataset100_results.json'
    manifest = json.loads((ROOT / 'datasetA_sample100/manifest.json').read_text())
    report = dict(dataset=manifest, records=[], warmups=[], status='loading',
        method='Original FunASR AutoModel.generate, text only, FP16, beam=1, batch=1, resident model; 310B compatibility retained. Raw format=2 weights; no fused RMSNorm, OM encoder or shared beam prefix. Loading and explicit warmups excluded.')

    def save():
        rows = [r for r in report['records'] if 'seconds' in r]
        if rows:
            times = [r['seconds'] for r in rows]
            report['summary'] = dict(count=len(rows), errors=sum('error' in r for r in report['records']),
                mean_seconds=statistics.mean(times), median_seconds=statistics.median(times),
                p95_seconds=percentile(times, .95), min_seconds=min(times), max_seconds=max(times),
                total_inference_seconds=sum(times),
                aggregate_rtf=sum(times)/sum(r['audio_seconds'] for r in rows))
            optimized = json.loads((ROOT / 'dataset100_results.json').read_text())
            refs = {r['sample_id']: r for r in optimized['records'] if r['num_beams']==1 and 'seconds' in r}
            pairs = [(r, refs[r['sample_id']]) for r in rows if r['sample_id'] in refs]
            if pairs:
                report['comparison'] = dict(paired_count=len(pairs),
                    same_text=sum(a['text']==b['text'] for a,b in pairs),
                    original_mean_seconds=statistics.mean(a['seconds'] for a,b in pairs),
                    optimized_mean_seconds=statistics.mean(b['seconds'] for a,b in pairs),
                    speedup=sum(a['seconds'] for a,b in pairs)/sum(b['seconds'] for a,b in pairs))
        temp=output.with_suffix('.tmp')
        temp.write_text(json.dumps(report, ensure_ascii=False, indent=2))
        temp.replace(output)

    save()
    rec = None
    try:
        start=time.perf_counter()
        rec=NanoNpuRecognizer(prepack_encoder=False, fused_rms=False, encoder_backend='torch')
        for module in rec.nano.modules():
            if isinstance(module, NpuLinear):
                module.weight=torch.nn.Parameter(torch_npu.npu_format_cast(module.weight.detach(), 2), requires_grad=False)
        rec.nano.ctc_decoder=None
        report['load_seconds']=time.perf_counter()-start
        report['status']='running'
        save()

        def run(sample):
            torch.manual_seed(20260904)
            with torch.inference_mode(), torch.autocast('npu', dtype=torch.float16):
                torch.npu.synchronize()
                start=time.perf_counter()
                result=rec.wrapper.generate(input=sample['path'], device='npu:0', llm_dtype='fp16',
                    max_length=64, llm_kwargs={'do_sample':False, 'num_beams':1, 'use_cache':True})
                torch.npu.synchronize()
                elapsed=time.perf_counter()-start
            return dict(sample_id=sample['id'], audio=sample['audio'], audio_seconds=sample['seconds'],
                duration_stratum=sample['duration_stratum'], reference_text=sample['text'],
                num_beams=1, seconds=elapsed, text=str(result[0]['text']))

        ordered=sorted(manifest['samples'], key=lambda r:r['seconds'])
        for sample in [ordered[0], ordered[len(ordered)//2], ordered[-1]]:
            report['warmups'].append(run(sample)); save()
        for i,sample in enumerate(manifest['samples']):
            try:
                row=run(sample)
            except Exception as e:
                row=dict(sample_id=sample['id'], audio=sample['audio'], error=str(e))
                traceback.print_exc()
            report['records'].append(row); save()
            print(f'{i+1}/{len(manifest["samples"])}',json.dumps(row,ensure_ascii=False),flush=True)
        report['status']='complete'; save()
        print(json.dumps(report.get('summary'),ensure_ascii=False),flush=True)
    except BaseException as e:
        report.update(status='failed', fatal_error=str(e)); save()
        raise
    finally:
        if rec is not None: rec.close()

if __name__=='__main__':
    main()
