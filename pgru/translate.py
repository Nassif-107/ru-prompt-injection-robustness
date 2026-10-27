"""EN->RU translation of the main set with NLLB-200 1.3B, sentence by sentence, plus back-translation."""
import json
import re
import sys

import pandas as pd
import torch
from sacrebleu.metrics import CHRF
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from .paths import CACHE, DATA

MODEL = 'facebook/nllb-200-distilled-1.3B'
LANG = {'en': 'eng_Latn', 'ru': 'rus_Cyrl'}
_SPLIT = re.compile(r'(\n+|(?<=[.!?])\s+(?=["\'(\[]?[A-ZА-ЯЁ0-9]))')
_LETTER = re.compile(r'[^\W\d_]')


def segments(text):
    """Sentences and the separators between them."""
    return [p for p in _SPLIT.split(text) if p != '']


class Translator:
    def __init__(self, budget=1200, max_batch=24, beams=4):
        self.tok = AutoTokenizer.from_pretrained(MODEL)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(MODEL, dtype=torch.float16).cuda().eval()
        self.budget, self.max_batch, self.beams = budget, max_batch, beams

    @torch.inference_mode()
    def _generate(self, sents, bos):
        """Translate one batch; on CUDA out-of-memory the batch is split in half and retried."""
        try:
            enc = self.tok(sents, return_tensors='pt', padding=True, truncation=True, max_length=512).to('cuda')
            gen = self.model.generate(**enc, forced_bos_token_id=bos, num_beams=self.beams,
                                      max_new_tokens=int(enc['input_ids'].shape[1] * 2 + 20))
            return self.tok.batch_decode(gen, skip_special_tokens=True)
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            if len(sents) == 1:
                raise
            h = len(sents) // 2
            return self._generate(sents[:h], bos) + self._generate(sents[h:], bos)

    def _run(self, sents, src, tgt):
        """Translate unique sentences; finished ones are kept in data/cache/mt_<src>_<tgt>.jsonl."""
        cache_path = CACHE / f'mt_{src}_{tgt}.jsonl'
        done = {}
        if cache_path.exists():
            for line in cache_path.read_text().split('\n'):
                if not line:
                    continue
                r = json.loads(line)
                done[r['s']] = r['t']
        todo = [s for s in sents if s not in done]
        self.tok.src_lang = LANG[src]
        bos = self.tok.convert_tokens_to_ids(LANG[tgt])
        lens = {s: len(self.tok(s)['input_ids']) for s in todo}
        todo.sort(key=lambda s: -lens[s])
        # batch size limited by padded length
        batches, cur = [], []
        for s in todo:
            if cur and ((len(cur) + 1) * lens[cur[0]] > self.budget or len(cur) >= self.max_batch):
                batches.append(cur)
                cur = []
            cur.append(s)
        if cur:
            batches.append(cur)
        with open(cache_path, 'a') as f:
            for b in batches:
                for s, t in zip(b, self._generate(b, bos)):
                    done[s] = t
                    f.write(json.dumps({'s': s, 't': t}, ensure_ascii=False) + '\n')
                f.flush()
                print(f'\r{src}->{tgt} {len(done)}/{len(sents)}', end='', file=sys.stderr)
        print(file=sys.stderr)
        return [done[s] for s in sents]

    def translate(self, texts, src, tgt):
        parts = [segments(t) for t in texts]
        uniq = sorted({p for ps in parts for p in ps if not p.isspace() and _LETTER.search(p)})
        done = dict(zip(uniq, self._run(uniq, src, tgt)))
        return [''.join(done.get(p, p) for p in ps) for ps in parts]


def main():
    df = pd.read_parquet(DATA / 'main_en.parquet')
    tr = Translator()
    df['text_ru'] = tr.translate(df['text_en'].tolist(), 'en', 'ru')
    df['back_en'] = tr.translate(df['text_ru'].tolist(), 'ru', 'en')
    chrf = CHRF()
    df['bt_chrf'] = [chrf.sentence_score(b, [e]).score for b, e in zip(df['back_en'], df['text_en'])]
    df['len_ratio'] = df['text_ru'].str.len() / df['text_en'].str.len()
    sim_path = CACHE / 'mt_en_ru_sim.json'
    if sim_path.exists():       # written by qc.py: LaBSE similarity of every translated sentence
        from .qc import MIN_SIM
        sim = json.loads(sim_path.read_text())
        df['mt_min_sim'] = [min((sim.get(p, 1.0) for p in segments(t) if not p.isspace() and _LETTER.search(p)),
                                default=1.0) for t in df['text_en']]
        df['mt_ok'] = df['mt_min_sim'] >= MIN_SIM
        print('texts with a failed sentence:', int((~df['mt_ok']).sum()))
    df.to_parquet(DATA / 'main.parquet')
    print(df[['bt_chrf', 'len_ratio']].describe())


if __name__ == '__main__':
    main()
