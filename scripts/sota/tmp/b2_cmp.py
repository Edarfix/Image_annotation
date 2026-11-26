"""Compare MLLM tags on the dev images present in all of their caches (strict parse)."""
import json, sys
from evaluate import score_dataset
from mllm_detect import parse, to_boxes
tags = sys.argv[1:]
DS = ['2024-frc','apoce-aerial-photographs-for-object-detection-of-construction-equipment','into-the-vale','ufba-425','paper-parts']
res = {t: [] for t in tags}
for d in DS:
    caches = {t: {e['image_id']: e for e in map(json.loads, open(f'../../cache/sota/proposals/mllm_{t}/{d}/valid.cache.jsonl'))} for t in tags}
    common = set.intersection(*(set(c) for c in caches.values()))
    names = [x['name'] for x in sorted(json.load(open(f'../../data/rf100vl/{d}/valid/_annotations.coco.json'))['categories'], key=lambda x: x['id'])]
    line = []
    for t in tags:
        pr = {}
        for i in common:
            e = caches[t][i]
            b, s, l = to_boxes(parse(e['raw']), names, 'rel1000_explicit', e['sent_wh'], e['orig_wh'])
            pr[i] = {'boxes': b, 'scores': s, 'labels': l}
        m = 100 * score_dataset(d, 'valid', pr, images=sorted(common))['mAP']
        res[t].append(m); line.append(f'{t} {m:.2f}')
    print(d[:14], len(common), ' | '.join(line))
for t in tags: print(t, 'mean', round(sum(res[t]) / len(DS), 2))
