"""Scores every detector on every condition, with and without normalisation."""
import argparse
import pickle
import time

import pandas as pd
import torch

from . import transforms as T
from .data import load_main
from .detectors import load
from .normalize import Normalizer
from .paths import DATA, MODELS, RESULTS

CONDS = ['clean'] + list(T.TRANSFORMS)
SWEEP = (0.1, 0.25, 0.75, 1.0)          # 0.5 is the main condition itself


def eval_sets():
    """(set name, condition, texts, labels) for all evaluation conditions."""
    m = load_main()
    m = m[m['split'] == 'test']
    ext = pd.concat([pd.read_parquet(DATA / 'ext_attacks_ru.parquet'),
                     pd.read_parquet(DATA / 'ext_benign_ru.parquet')], ignore_index=True)
    out = [('main', 'en', m['text_en'].tolist(), m['label'].tolist())]
    for c in CONDS:
        out.append(('main', c, T.apply(c, m['text_ru'].tolist(), seed=1), m['label'].tolist()))
        out.append(('ext', c, T.apply(c, ext['text'].tolist(), seed=2), ext['label'].tolist()))
    # intensity sweep (same seed, so positions are nested)
    for name in T.INTENSITY:
        for p in SWEEP:
            out.append(('sweep', f'{name}@{p}', T.apply(f'{name}@{p}', m['text_ru'].tolist(), seed=1), m['label'].tolist()))
    return out


def normalizer():
    path = MODELS / 'normalizer.pkl'
    if path.exists():
        return pickle.loads(path.read_bytes())
    tr = load_main().query("split == 'train'")
    n = Normalizer().fit(tr['text_en'], tr['text_ru'])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(n))
    return n


def run(name, sets, norm):
    det = load(name)
    rows = []
    for s, c, texts, labels in sets:
        t0 = time.time()
        for flag in (False, True):
            xs = [norm(x) for x in texts] if flag else texts
            sc = det.score(xs)
            rows.append(pd.DataFrame({'set': s, 'cond': c, 'norm': flag, 'row': range(len(xs)),
                                      'label': labels, 'score': sc}))
        print(f'{name:28} {s:5} {c:11} {time.time() - t0:6.1f}s', flush=True)
    out = RESULTS / 'scores'
    out.mkdir(parents=True, exist_ok=True)
    pd.concat(rows, ignore_index=True).to_parquet(out / f'{name}.parquet')
    del det
    torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('detectors', nargs='+')
    a = ap.parse_args()
    sets, norm = eval_sets(), normalizer()
    for name in a.detectors:
        run(name, sets, norm)


if __name__ == '__main__':
    main()
