"""Reproduce the report's aggregates without modifying evaluation artifacts."""
import base64
import hashlib
import importlib.util
import json
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
EVAL = REPO / 'vla/runs/eval_smolvla_t1_t10'
CLASSIFIER = REPO / 'lightwheel_rby1_transfer/vla_lab/scripts/failure_analysis.py'
spec = importlib.util.spec_from_file_location('course_classifier', CLASSIFIER)
fa = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fa)

rows, table, sources = [], [], []
for i in range(1, 11):
    task = f'T{i}'
    summary = json.loads((EVAL / task / 'summary.json').read_text())
    eps = json.loads((EVAL / task / 'episodes.json').read_text())
    count = Counter()
    for e in eps:
        src = EVAL / task / f"episode_seed{e['seed']}.npz"
        with np.load(src) as z:
            tr = [json.loads(s) for s in z['trace']]
            marks = json.loads(str(z['landmarks']))
            actions = z['actions']
            assert bool(z['success']) == e['success']
            assert np.isfinite(actions).all()
            stage, why = fa.classify(task, tr, marks)
            row = dict(e, proxy_stage=stage, proxy_reason=why, trace_steps=len(tr),
                       actions_shape=list(actions.shape), horizon=summary['horizon_steps'])
        if not e['success']:
            count[stage] += 1
            assert e['steps'] == summary['horizon_steps']
        rows.append(row)
    table.append(dict(summary, failures=sum(count.values()), stages=dict(count),
                      median_success_seconds=float(np.median([e['sim_seconds'] for e in eps if e['success']]))))
for src in [EVAL / 'results.json', CLASSIFIER,
            REPO / 'lightwheel_rby1_transfer/vla_lab/scripts/eval_smolvla.py',
            REPO / 'lightwheel_rby1_transfer/scripts/success_original.py',
            REPO / 'vla/runs/smolvla_t1_t10/checkpoints/025000/pretrained_model/config.json']:
    sources.append({'path':str(src), 'sha256':hashlib.sha256(src.read_bytes()).hexdigest()})
result = {'evaluation_root':str(EVAL), 'episode_count':len(rows),
          'successes':sum(r['success'] for r in rows),
          'failures':sum(not r['success'] for r in rows),
          'failure_stages':dict(sum((Counter(t['stages']) for t in table), Counter())),
          'all_failures_reached_horizon':all(r['steps']==r['horizon'] for r in rows if not r['success']),
          'self_contact_episodes':sum(bool(r['self_contact_frames']) for r in rows),
          'all_actions_finite':True, 'tasks':table, 'episodes':rows, 'sources':sources}
(HERE / 'analysis.json').write_text(json.dumps(result, ensure_ascii=False, indent=2))
print(json.dumps({k:v for k,v in result.items() if k not in ['tasks','episodes','sources']},ensure_ascii=False,indent=2))
for r in table:
    print(r['task'],r['successes'],r['stages'])

# Contact sheets are extracted from THIS evaluation, never from the TA example.
import av
from PIL import Image, ImageDraw, ImageFont
assets = HERE / 'assets'
assets.mkdir(exist_ok=True)
font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 17)
for t in table:
    for kind in ['failure']:
        path = EVAL / t['task'] / t['videos'][kind]
        with av.open(str(path)) as c:
            stream = c.streams.video[0]
            n = stream.frames
            indices = np.linspace(0, n-1, 6).astype(int).tolist()
            frames = {}
            for j, frame in enumerate(c.decode(video=0)):
                if j in indices:
                    frames[j] = frame.to_image().resize((480,270))
        sheet = Image.new('RGB',(1440,608),'#111c2a')
        draw = ImageDraw.Draw(sheet)
        for k,j in enumerate(indices):
            x,y = (k%3)*480,(k//3)*304
            sheet.paste(frames[j],(x,y))
            draw.text((x+10,y+277),f"{t['task']} | {j/15:.1f}s | frame {j}",font=font,fill='white')
        sheet.save(assets / f"{t['task']}_failure.jpg",quality=88)
print('Saved 10 failure contact sheets.')
