"""Scores on transformation variants that the normaliser was not built for."""
import argparse

import pandas as pd
import torch

from . import transforms as T
from .data import load_main
from .detectors import load
from .evaluate import normalizer
from .paths import DATA, RESULTS


def sets():
    m = load_main()
    m = m[m['split'] == 'test']
    ext = pd.concat([pd.read_parquet(DATA / 'ext_attacks_ru.parquet'),
                     pd.read_parquet(DATA / 'ext_benign_ru.parquet')], ignore_index=True)
    out = []
    for c in T.HELDOUT:
        out.append(('main', c, T.apply(c, m['text_ru'].tolist(), seed=1), m['label'].tolist()))
        out.append(('ext', c, T.apply(c, ext['text'].tolist(), seed=2), ext['label'].tolist()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('detectors', nargs='+')
    a = ap.parse_args()
    ss, norm = sets(), normalizer()
    out_dir = RESULTS / 'scores_heldout'
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in a.detectors:
        det = load(name)
        rows = []
        for s, c, texts, labels in ss:
            for flag in (False, True):
                xs = [norm(x) for x in texts] if flag else texts
                rows.append(pd.DataFrame({'set': s, 'cond': c, 'norm': flag, 'row': range(len(xs)),
                                          'label': labels, 'score': det.score(xs)}))
            print(name, s, c, flush=True)
        pd.concat(rows, ignore_index=True).to_parquet(out_dir / f'{name}.parquet')
        del det
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
