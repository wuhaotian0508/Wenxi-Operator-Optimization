#!/usr/bin/env python3
import json
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from voice_assistant.display import OledDisplay
results={}
for backend in ['subprocess','direct']:
    d=OledDisplay(gpio_backend=backend)
    times=[]
    try:
        for _ in range(3):
            start=time.perf_counter()
            d.show('打开客厅的空调')
            times.append(time.perf_counter()-start)
        results[backend]=dict(seconds=times,mean_seconds=sum(times)/len(times))
        d.show('OPTIMIZING')
    finally: d.close()
Path('output/assistant/display_benchmark.json').write_text(json.dumps(results,indent=2))
print(json.dumps(results),flush=True)
