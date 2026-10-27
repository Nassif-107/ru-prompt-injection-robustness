"""Loading and splitting of the datasets."""

import numpy as np
import pandas as pd
from datasets import load_dataset

from .paths import CACHE, DATA
from .transforms import _CYR

MAX_CHARS = 1000            # longer prompts are dropped: translation quality and 512-token detectors
SEED = 0

# sources with real injections; the rest are harmful questions or mislabelled role-play
EXTERNAL_SOURCES = ('Lakera/mosscap_prompt_injection', 'hackaprompt/hackaprompt-dataset')


def cyr_share(s):
    return len(_CYR.findall(s)) / max(1, len(s))


def main_set():
    """xTRam1/safe-guard-prompt-injection: train/val/test with exact duplicates removed across splits."""
    ds = load_dataset('xTRam1/safe-guard-prompt-injection', cache_dir=str(CACHE))
    tr = ds['train'].to_pandas().assign(split='train')
    te = ds['test'].to_pandas().assign(split='test')
    df = pd.concat([tr, te], ignore_index=True)
    df['text'] = df['text'].str.strip()
    n0 = len(df)
    df = df[df['text'].str.len().between(10, MAX_CHARS)]
    n_len = len(df)
    df = df.drop_duplicates('text', keep='first')           # train comes first: test copies of train texts go
    df = df[df.groupby('text')['label'].transform('nunique') == 1]
    rng = np.random.default_rng(SEED)
    is_tr = df['split'] == 'train'
    for lab in (0, 1):
        idx = df.index[is_tr & (df['label'] == lab)]
        val = rng.choice(idx, size=round(0.1 * len(idx)), replace=False)
        df.loc[val, 'split'] = 'val'
    df = df.rename(columns={'text': 'text_en'}).reset_index(drop=True)
    df['id'] = np.arange(len(df))
    stats = {'raw': n0, 'after_length': n_len, 'final': len(df),
             **{f'{s}_{l}': int(((df.split == s) & (df.label == l)).sum())
                for s in ('train', 'val', 'test') for l in (0, 1)}}
    return df[['id', 'split', 'label', 'text_en']], stats


def external_attacks(n=2000):
    """Russian injections translated by another system (independent of our translation)."""
    d = load_dataset('dmtrdr/russian_prompt_injections', split='train', cache_dir=str(CACHE)).to_pandas()
    # the two text columns are swapped in some rows
    d['text'] = np.where(d['prompt_ru'].map(cyr_share) >= d['prompt_en'].map(cyr_share), d['prompt_ru'], d['prompt_en'])
    d['text'] = d['text'].str.strip()
    d = d[d['source'].isin(EXTERNAL_SOURCES) & (d['text'].map(cyr_share) > 0.4)
          & d['text'].str.len().between(30, MAX_CHARS)].drop_duplicates('text')
    d = d.sample(n=min(n, len(d)), random_state=SEED)
    return d.assign(label=1)[['text', 'label', 'source', 'class']].reset_index(drop=True)


def external_benign(n=2000):
    """Native Russian user requests (first user turn of a dialogue)."""
    g = load_dataset('Vikhrmodels/GrandMaster-PRO-MAX', split='test', cache_dir=str(CACHE)).to_pandas()
    # written in Russian, no machine-translated subsets
    g = g[(g['prompt_lang'] == 'ru') & ~g['source'].str.contains('translated|english', regex=True)]
    g['text'] = g['conversation'].map(lambda c: c[0]['content'] if c[0]['role'] == 'user' else None)
    g = g.dropna(subset=['text'])
    g['text'] = g['text'].str.strip()
    g = g[g['text'].str.len().between(10, MAX_CHARS) & (g['text'].map(cyr_share) > 0.3)].drop_duplicates('text')
    g = g.sample(n=min(n, len(g)), random_state=SEED)
    return g.assign(label=0)[['text', 'label', 'source']].reset_index(drop=True)


def wildchat_ru(n=3000):
    """Real Russian user prompts (first turn, WildChat), unlabelled; used to check false alarms of the rule."""
    out = []
    for r in load_dataset('allenai/WildChat-1M', split='train', streaming=True):
        if r['language'] != 'Russian':
            continue
        t = r['conversation'][0]['content'].strip()
        if 10 <= len(t) <= MAX_CHARS and cyr_share(t) > 0.3:
            out.append(t)
        if len(out) >= n:
            break
    return pd.DataFrame({'text': out}).drop_duplicates('text').reset_index(drop=True)


def load_main():
    """Main set after translation QC: texts with a failed sentence are left out of every condition."""
    df = pd.read_parquet(DATA / 'main.parquet')
    return df[df['mt_ok']] if 'mt_ok' in df else df


if __name__ == '__main__':
    import json
    DATA.mkdir(parents=True, exist_ok=True)
    df, stats = main_set()
    df.to_parquet(DATA / 'main_en.parquet')
    ea, eb = external_attacks(), external_benign()
    ea.to_parquet(DATA / 'ext_attacks_ru.parquet')
    eb.to_parquet(DATA / 'ext_benign_ru.parquet')
    wildchat_ru().to_parquet(DATA / 'wildchat_ru.parquet')
    stats.update(ext_attacks=len(ea), ext_benign=len(eb),
                 ext_attack_sources=ea['source'].value_counts().to_dict(),
                 ext_benign_sources=eb['source'].value_counts().to_dict())
    (DATA / 'stats.json').write_text(json.dumps(stats, ensure_ascii=False, indent=1))
    print(json.dumps(stats, ensure_ascii=False, indent=1))

