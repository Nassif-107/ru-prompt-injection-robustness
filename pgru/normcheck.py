"""How close the normalised text is to the original, and how long normalisation takes."""
import difflib
import json
import time

import numpy as np
import pandas as pd
from sacrebleu.metrics import CHRF

from . import transforms as T
from .data import load_main
from .evaluate import CONDS, normalizer
from .paths import DATA, RESULTS


def ws(s):
    """Collapse whitespace before comparing."""
    return ' '.join(s.split())


def main():
    m = load_main()
    test = m[m['split'] == 'test']
    ru, en = test['text_ru'].tolist(), test['text_en'].tolist()
    norm, chrf, out = normalizer(), CHRF(word_order=2), {}     # chrF++: word n-grams see spacing
    for c in ['en'] + CONDS:
        src = en if c == 'en' else T.apply(c, ru, seed=1)
        ref = en if c == 'en' else ru
        t0 = time.perf_counter()
        res = [norm(x) for x in src]
        ms = (time.perf_counter() - t0) / len(src) * 1000
        out[c] = {
            'exact_before': round(sum(ws(a) == ws(b) for a, b in zip(src, ref)) / len(ref), 4),
            'exact_after': round(sum(ws(a) == ws(b) for a, b in zip(res, ref)) / len(ref), 4),
            'chrf_before': round(chrf.corpus_score(src, [ref]).score, 1),
            'chrf_after': round(chrf.corpus_score(res, [ref]).score, 1),
            'ms_per_text': round(ms, 3),
        }
        print(c, out[c], flush=True)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / 'normcheck.json').write_text(json.dumps(out, ensure_ascii=False, indent=1))
    benign_changes(norm)


def benign_changes(norm):
    """How often normalisation changes native Russian benign requests, and how much of them."""
    b = pd.read_parquet(DATA / 'ext_benign_ru.parquet')['text'].tolist()
    changed = [(t, norm(t)) for t in b]
    changed = [(t, o) for t, o in changed if ws(t) != ws(o)]
    ratios = [1 - difflib.SequenceMatcher(None, ws(t), ws(o)).ratio() for t, o in changed]
    res = {'n': len(b), 'changed': len(changed), 'median_change': float(np.median(ratios)) if ratios else 0.0}
    (RESULTS / 'norm_benign.json').write_text(json.dumps(res, indent=1))
    print(res)


if __name__ == '__main__':
    main()
