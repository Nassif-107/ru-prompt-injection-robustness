"""Detector scores after normalisation steps 1-3 (steps 0 and 4 come from evaluate.py)."""
import argparse

import pandas as pd
import torch

from . import transforms as T
from .data import load_main
from .detectors import load
from .evaluate import CONDS, normalizer
from .normalize import STEPS
from .paths import RESULTS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('detectors', nargs='+')
    a = ap.parse_args()
    m = load_main()
    m = m[m['split'] == 'test']
    conds = CONDS + list(T.HELDOUT)
    texts = {c: T.apply(c, m['text_ru'].tolist(), seed=1) for c in conds}
    norm = normalizer()
    variants = {}
    for k in (1, 2, 3):
        norm.steps = set(STEPS[:k])
        variants[k] = {c: [norm(x) for x in xs] for c, xs in texts.items()}
    out_dir = RESULTS / 'scores_ablation'
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in a.detectors:
        det = load(name)
        rows = []
        for k, by_cond in variants.items():
            for c, xs in by_cond.items():
                rows.append(pd.DataFrame({'step': k, 'cond': c, 'row': range(len(xs)),
                                          'label': m['label'].tolist(), 'score': det.score(xs)}))
        pd.concat(rows, ignore_index=True).to_parquet(out_dir / f'{name}.parquet')
        print(name, flush=True)
        del det
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
