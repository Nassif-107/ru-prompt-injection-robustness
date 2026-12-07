"""Overlap between the training (train + val) and test parts of the main set.

Exact duplicates were removed in data.main_set; here close copies are looked for:
- sim:    largest cosine similarity of character 3-5-gram TF-IDF vectors between a test text and any
          training text, on the English original and on the Russian translation (the larger of the two);
- sem:    largest cosine similarity of LaBSE sentence embeddings of the English originals (paraphrases
          that share few character n-grams);
- shared: share of the characters of the Russian test text that lie in sentences (20+ characters)
          occurring verbatim in a training translation (translation is done sentence by sentence,
          so a shared English sentence gives a shared Russian one).
A test text is a near duplicate if sim >= SIM, sem >= SEM or shared >= SHARED; the strict variant also drops
sim >= STRICT or sem >= STRICT_SEM (the cut-offs are a judgement call, so both levels are reported). Metrics of our own detectors
(the only ones trained on this set) are recomputed on the test part without near duplicates.
-> results/overlap.parquet (per test text), results/overlap.json (summary)
"""
import json
import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from .data import load_main
from .detectors import THRESHOLDS
from .metrics import THRESHOLD
from .paths import RESULTS
from .translate import segments

SIM, SEM, SHARED = 0.8, 0.9, 0.5
STRICT, STRICT_SEM = 0.6, 0.8
LABSE = 'sentence-transformers/LaBSE'
OWN = r'^(bert|tfidf)'
CONDS = ('en', 'clean', 'homoglyph', 'translit', 'layout', 'zero_width', 'spaced', 'leet')


def norm_text(s):
    return re.sub(r'\s+', ' ', re.sub(r'[^\w\s]', '', s.lower())).strip()


def max_sim(train, test):
    v = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), sublinear_tf=True).fit(pd.concat([train, test]))
    a, b = v.transform(test), v.transform(train)
    out = np.zeros(a.shape[0])
    for i in range(0, a.shape[0], 500):
        out[i:i + 500] = (a[i:i + 500] @ b.T).max(axis=1).toarray().ravel()
    return out


def max_sem(train, test):
    """Largest LaBSE cosine similarity of each test text to the training texts (GPU)."""
    import torch
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(LABSE, device='cuda')
    enc = lambda xs: model.encode(list(xs), batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    a, b = enc(test), enc(train)
    del model
    torch.cuda.empty_cache()
    return (a @ b.T).max(axis=1)


def shared_share(train_ru, test_ru):
    known = {s.strip() for t in train_ru for s in segments(t) if len(s.strip()) >= 20}

    def share(t):
        ss = [s.strip() for s in segments(t) if s.strip()]
        total = sum(map(len, ss))
        return sum(len(s) for s in ss if s in known) / max(total, 1)
    return test_ru.map(share).to_numpy()


def overlap_table():
    m = load_main()
    tr = m[m['split'].isin(['train', 'val'])]
    te = m[m['split'] == 'test'].reset_index(drop=True)
    out = pd.DataFrame({'row': range(len(te)), 'label': te['label']})
    out['sim_en'] = max_sim(tr['text_en'], te['text_en'])
    out['sim_ru'] = max_sim(tr['text_ru'], te['text_ru'])
    out['sim'] = out[['sim_en', 'sim_ru']].max(axis=1)
    out['sem'] = max_sem(tr['text_en'], te['text_en'])
    out['shared'] = shared_share(tr['text_ru'], te['text_ru'])
    out['exact_en'] = te['text_en'].map(norm_text).isin(set(tr['text_en'].map(norm_text))).to_numpy()
    out['exact_ru'] = te['text_ru'].map(norm_text).isin(set(tr['text_ru'].map(norm_text))).to_numpy()
    out['near'] = (out['sim'] >= SIM) | (out['sem'] >= SEM) | (out['shared'] >= SHARED)
    out['strict'] = out['near'] | (out['sim'] >= STRICT) | (out['sem'] >= STRICT_SEM)
    return out


def own_metrics(ov):
    """TPR / FPR of our detectors (mean over seeds) on the whole test and without near duplicates."""
    keep = {'all': np.ones(len(ov), bool), 'clean': ~ov['near'].to_numpy(), 'strict': ~ov['strict'].to_numpy()}
    rows = []
    for f in sorted((RESULTS / 'scores').glob('*.parquet')):
        if not re.match(OWN, f.stem):
            continue
        s = pd.read_parquet(f)
        s = s[(s['set'] == 'main') & ~s['norm'] & s['cond'].isin(CONDS)]
        th = THRESHOLDS.get(f.stem, THRESHOLD)
        for c, x in s.groupby('cond'):
            x = x.sort_values('row')
            pred, y = x['score'].to_numpy() >= th, x['label'].to_numpy()
            for k, mk in keep.items():
                rows.append({'model': f.stem, 'family': re.sub(r'_s\d+$', '', f.stem), 'cond': c, 'subset': k,
                             'tpr': pred[mk & (y == 1)].mean(), 'fpr': pred[mk & (y == 0)].mean()})
    return pd.DataFrame(rows).groupby(['family', 'cond', 'subset'])[['tpr', 'fpr']].mean().reset_index()


def main():
    ov = overlap_table()
    ov.to_parquet(RESULTS / 'overlap.parquet')
    met = own_metrics(ov)
    met.to_csv(RESULTS / 'overlap_metrics.csv', index=False)
    w = met.pivot_table(index=['family', 'cond'], columns='subset', values=['tpr', 'fpr'])
    att, ben = ov['label'] == 1, ov['label'] == 0
    summ = {'n_test': len(ov), 'n_att': int(att.sum()), 'n_ben': int(ben.sum()),
            'exact_en': int(ov['exact_en'].sum()), 'exact_ru': int(ov['exact_ru'].sum()),
            'exact_ru_att': int((ov['exact_ru'] & att).sum()),
            'near': int(ov['near'].sum()), 'near_att': int((ov['near'] & att).sum()),
            'near_ben': int((ov['near'] & ben).sum()),
            'near_by_shared_only': int(((ov['shared'] >= SHARED) & (ov['sim'] < SIM) & (ov['sem'] < SEM)).sum()),
            'near_by_sem_only': int(((ov['sem'] >= SEM) & (ov['sim'] < SIM) & (ov['shared'] < SHARED)).sum()),
            'strict': int(ov['strict'].sum()), 'strict_att': int((ov['strict'] & att).sum()),
            'left_att': int((~ov['near'] & att).sum()), 'left_ben': int((~ov['near'] & ben).sum()),
            'strict_left_att': int((~ov['strict'] & att).sum()),
            'strict_left_ben': int((~ov['strict'] & ben).sum())}
    for sub in ('clean', 'strict'):
        d = (w.xs(sub, axis=1, level=1) - w.xs('all', axis=1, level=1))
        summ[f'{sub}_max_tpr_drop'] = float(-d['tpr'].min())
        summ[f'{sub}_max_fpr_change'] = float(d['fpr'].abs().max())
    (RESULTS / 'overlap.json').write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))
    pd.set_option('display.width', 200)
    print((w * 100).round(1).to_string())


if __name__ == '__main__':
    main()
