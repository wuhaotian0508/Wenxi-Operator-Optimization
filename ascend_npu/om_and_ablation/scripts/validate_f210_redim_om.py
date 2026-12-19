#!/usr/bin/env python3
"""Check original ReDimNet embeddings and warm latency on compiled 310B graphs."""
import json
import argparse
from pathlib import Path
import sys
import time
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--case', choices=['enrollment', 'command'])
    parser.add_argument('--om', help='Override model path for a single --case')
    parser.add_argument('--output')
    args = parser.parse_args()
    if args.om and not args.case:
        parser.error('--om requires --case')
    import torch
    from tsasr_f210.device import accelerator
    from tsasr_f210.acl_model import OmModel
    accelerator('npu:0')
    directory = Path('output/f210/redim')
    report = dict(status='incomplete', scope='Original frozen ReDimNet neural graph', cases=[])
    target = Path(args.output) if args.output else directory / 'validation.json'
    for name in ([args.case] if args.case else ['enrollment', 'command']):
        reference = np.load(directory / (name + '_reference.npz'))
        features = torch.from_numpy(reference['features']).npu().contiguous()
        selected = json.loads((directory / 'manifest.json').read_text()) if (directory / 'manifest.json').exists() else {}
        selected_path = selected.get('graphs', {}).get(str(features.shape[-1]), name + '.om')
        model_path = Path(args.om) if args.om else directory / selected_path
        runtime = OmModel(model_path, manage_runtime=False)
        try:
            times = []
            for _ in range(6):
                torch.npu.synchronize()
                started = time.perf_counter()
                value = runtime.run_tensors([features])[0]
                torch.npu.synchronize()
                times.append(time.perf_counter() - started)
            actual = value.cpu().numpy()
            expected = reference['embedding']
            cosine = float((actual * expected).sum() / (np.linalg.norm(actual) * np.linalg.norm(expected)))
            row = dict(name=name, om=str(model_path), shape=list(features.shape), seconds=times,
                       max_abs_error=float(np.abs(actual - expected).max()), cosine=cosine)
            report['cases'].append(row)
            target.write_text(json.dumps(report, indent=2))
            print(json.dumps(row), flush=True)
            try:
                assert np.isfinite(actual).all(), 'Non-finite compiled embedding'
                assert cosine > .9999, 'Compiled embedding direction differs'
                np.testing.assert_allclose(actual, expected, atol=.002, rtol=.03)
            except Exception:
                report['status'] = 'failed'
                target.write_text(json.dumps(report, indent=2))
                raise
            row['status'] = 'passed'
        finally:
            runtime.close()
    report['status'] = 'passed'
    target.write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
