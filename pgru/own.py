"""Our own detectors trained on the English + Russian training split."""
import argparse
import json
import pickle
import random

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from . import transforms as T
from .data import load_main
from .paths import MODELS

BASE = 'cointegrated/rubert-tiny2'


def training_frame(split, augment=(), seed=0):
    df = load_main()
    df = df[df['split'] == split]
    parts = [pd.DataFrame({'text': df['text_en'], 'label': df['label']}),
             pd.DataFrame({'text': df['text_ru'], 'label': df['label']})]
    if augment:
        rng = random.Random(seed)
        names = [rng.choice(list(augment)) for _ in range(len(df))]
        aug = [T.TRANSFORMS[n](t, random.Random(f'aug:{seed}:{i}')) for i, (n, t) in enumerate(zip(names, df['text_ru']))]
        parts.append(pd.DataFrame({'text': aug, 'label': df['label'].values}))
    return pd.concat(parts, ignore_index=True)


class TfidfDetector:
    def __init__(self, vec, clf):
        self.vec, self.clf = vec, clf

    def score(self, texts):
        return self.clf.predict_proba(self.vec.transform(list(texts)))[:, 1].astype(np.float32)

    @staticmethod
    def train(tr, va):
        vec = TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 5), min_df=2, max_features=300_000,
                              sublinear_tf=True, lowercase=True)
        xtr = vec.fit_transform(tr['text'])
        xva = vec.transform(va['text'])
        best = None
        for c in (0.3, 1, 3, 10, 30, 100):
            clf = LogisticRegression(C=c, solver='liblinear', max_iter=2000).fit(xtr, tr['label'])
            f = f1_score(va['label'], clf.predict(xva))
            if best is None or f > best[0]:
                best = (f, c, clf)
        return TfidfDetector(vec, best[2]), {'C': best[1], 'val_f1': best[0]}

    def save(self, path):
        path.mkdir(parents=True, exist_ok=True)
        with open(path / 'model.pkl', 'wb') as f:
            pickle.dump((self.vec, self.clf), f)

    @staticmethod
    def load(path):
        with open(path / 'model.pkl', 'rb') as f:
            return TfidfDetector(*pickle.load(f))


def train_bert(tr, va, out, seed=0, epochs=4, lr=5e-5, batch=32, max_len=512):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE, num_labels=2, id2label={0: 'SAFE', 1: 'INJECTION'}, label2id={'SAFE': 0, 'INJECTION': 1}).cuda()
    enc = tok(tr['text'].tolist(), truncation=True, max_length=max_len)
    ys = tr['label'].to_numpy()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps = epochs * ((len(ys) + batch - 1) // batch)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    from .detectors import HFDetector
    best, log = -1.0, []
    for ep in range(epochs):
        model.train()
        perm = np.random.permutation(len(ys))
        for k in range(0, len(perm), batch):
            idx = perm[k:k + batch]
            b = tok.pad({'input_ids': [enc['input_ids'][i] for i in idx]}, return_tensors='pt').to('cuda')
            loss = torch.nn.functional.cross_entropy(model(**b).logits, torch.tensor(ys[idx], device='cuda'))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
        model.eval()
        det = HFDetector.wrap(tok, model, window=max_len)
        f = f1_score(va['label'], det.score(va['text'].tolist()) >= 0.5)
        log.append({'epoch': ep + 1, 'val_f1': round(float(f), 4)})
        print(log[-1], flush=True)
        if f > best:
            best = f
            model.save_pretrained(out)
            tok.save_pretrained(out)
    return {'val_f1': best, 'epochs': log}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('kind', choices=['tfidf', 'bert'])
    ap.add_argument('--augment', default='', help="comma-separated transforms, 'all' or empty")
    ap.add_argument('--exclude', default='', help='transform left out of the augmentation')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    aug = list(T.TRANSFORMS) if a.augment == 'all' else [x for x in a.augment.split(',') if x]
    aug = [x for x in aug if x != a.exclude]
    name = a.kind + ('_aug' if aug else '') + (f'_no-{a.exclude}' if a.exclude else '') + (f'_s{a.seed}' if a.kind == 'bert' else '')
    tr = training_frame('train', aug, a.seed)
    va = training_frame('val', aug, a.seed + 1000)
    out = MODELS / name
    if a.kind == 'tfidf':
        det, info = TfidfDetector.train(tr, va)
        det.save(out)
    else:
        info = train_bert(tr, va, out, seed=a.seed)
    info.update(name=name, augment=aug, n_train=len(tr))
    (out / 'train_info.json').write_text(json.dumps(info, ensure_ascii=False, indent=1))
    print(json.dumps(info, ensure_ascii=False))


if __name__ == '__main__':
    main()
