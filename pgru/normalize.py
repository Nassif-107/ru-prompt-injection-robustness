"""Normalisation of detector input: Unicode, spelled-out words, look-alikes, layout and translit."""
import math
import re
import unicodedata
from collections import Counter

from .transforms import _CYR, HOMOGLYPHS, LAYOUT, TRANSLIT, layout, translit

_LAT = re.compile(r'[A-Za-z]')
_LAT2CYR = {v: k for k, v in HOMOGLYPHS.items()}
_DIGIT2CYR = {'0': 'о', '3': 'з', '4': 'ч', '6': 'б'}
_EN2RU = {v: k for k, v in LAYOUT.items()}
# reverse GOST 7.79-B, longest sequences first
_TR_REV = sorted(((v, k) for k, v in TRANSLIT.items()), key=lambda x: -len(x[0]))


def strip_format(text):
    text = unicodedata.normalize('NFKC', text)
    return ''.join(c for c in text if unicodedata.category(c) != 'Cf')


def _one_letter(tok, lead=False, trail=False):
    """A token of a spelled-out word."""
    m = re.fullmatch(r'(\W*)([^\W\d_](?:-[^\W\d_])?)(\W*)', tok)
    return bool(m) and (lead or not m.group(1)) and (trail or not m.group(3))


def join_spaced(text, min_run=4):
    """'и г н о р и р у й в с е' -> 'игнорируй все'."""
    parts = re.split(r'(\s+)', text)
    out, i = [], 0
    while i < len(parts):
        j = i
        if parts[i] and _one_letter(parts[i], lead=True):
            # extend the run while the next token is a bare letter after a single space
            while j + 2 < len(parts) and parts[j + 1] == ' ' and _one_letter(parts[j], lead=j == i) \
                    and _one_letter(parts[j + 2], trail=True):
                j += 2
                if not _one_letter(parts[j]):        # trailing punctuation closes the run
                    break
        if j > i and (j - i) // 2 + 1 >= min_run:
            out.append(''.join(parts[i:j + 1:2]))
            i = j + 1
        else:
            out.append(parts[i])
            i += 1
    return ''.join(out)


def fold_mixed(word):
    """Latin look-alikes and digit substitutes back to Cyrillic, only in words that contain Cyrillic."""
    if not _CYR.search(word):
        return word
    out = []
    for c in word:
        if c in _LAT2CYR:
            out.append(_LAT2CYR[c])
        elif c in _DIGIT2CYR:
            out.append(_DIGIT2CYR[c])
        elif c == 'b':
            out.append('ь')
        else:
            out.append(c)
    return ''.join(out)


def untranslit(word):
    out, i, low = [], 0, word.lower()
    while i < len(word):
        for lat, cyr in _TR_REV:
            if low.startswith(lat, i):
                out.append(cyr.upper() if word[i].isupper() else cyr)
                i += len(lat)
                break
        else:
            out.append(word[i])
            i += 1
    return ''.join(out)


def unlayout(word):
    return ''.join(_EN2RU.get(c, c) for c in word)


class CharLM:
    """Character trigram model with add-k smoothing over word-like tokens."""

    def __init__(self, k=0.1):
        self.k, self.tri, self.bi, self.vocab = k, Counter(), Counter(), set()

    def fit(self, words):
        for w in words:
            s = f'^^{w.lower()}$'
            self.vocab.update(s)
            for i in range(2, len(s)):
                self.tri[s[i - 2:i + 1]] += 1
                self.bi[s[i - 2:i]] += 1
        return self

    def logp(self, w):
        s, v = f'^^{w.lower()}$', len(self.vocab) + 1
        return sum(math.log((self.tri[s[i - 2:i + 1]] + self.k) / (self.bi[s[i - 2:i]] + self.k * v))
                   for i in range(2, len(s))) / (len(s) - 2)


STEPS = ('unicode', 'spaced', 'fold', 'scripts')    # cumulative steps, used for the ablation


class Normalizer:
    def __init__(self, margin=0.3, window=2):
        self.margin, self.window = margin, window
        self.lms = None
        self.steps = set(STEPS)

    def fit(self, en_texts, ru_texts):
        en = [w for t in en_texts for w in t.split() if _LAT.search(w)]
        ru = [w for t in ru_texts for w in t.split() if _CYR.search(w)]
        self.lms = {
            'en': CharLM().fit(en),
            'layout': CharLM().fit(layout(w) for w in ru),
            'translit': CharLM().fit(translit(w) for w in ru),
        }
        return self

    @staticmethod
    def _token_class(w):
        """Token class: cyr, punct, fixed (acronyms, digits), short or word."""
        if _CYR.search(w):
            return 'cyr'
        letters = [c for c in w if c.isalpha()]
        if not _LAT.search(w):
            return 'punct'
        if sum(c.isupper() for c in letters) >= 2 or any(c.isdigit() for c in w):
            return 'fixed'
        return 'short' if len(letters) < 3 else 'word'

    def _decide(self, words, cls):
        """'en', 'layout' or 'translit' for every word token, smoothed over the neighbouring word tokens."""
        scores = [{k: lm.logp(w) for k, lm in self.lms.items()} if c in ('word', 'fixed', 'short') else None
                  for w, c in zip(words, cls)]
        out = [None] * len(words)
        for i, c in enumerate(cls):
            if c != 'word':
                continue
            acc = Counter()
            for j in range(max(0, i - self.window), min(len(words), i + self.window + 1)):
                if cls[j] == 'word':
                    for k, v in scores[j].items():
                        acc[k] += v
            best = max(acc, key=acc.get)
            out[i] = best if best == 'en' or acc[best] - acc['en'] > self.margin else 'en'
        decided = [k for k in out if k]
        votes = Counter(decided)
        text_kind = next((k for k, v in votes.most_common(1) if k != 'en' and v >= 0.5 * len(decided)), None)
        for i, c in enumerate(cls):
            if c not in ('short', 'punct', 'fixed'):
                continue
            # short words and punctuation follow their neighbours
            left = next((out[j] for j in range(i - 1, max(-1, i - 3), -1) if cls[j] == 'word'), None)
            right = next((out[j] for j in range(i + 1, min(len(words), i + 3)) if cls[j] == 'word'), None)
            near = {k for k in (left, right) if k}
            kind = near.pop() if len(near) == 1 else text_kind
            if c == 'short':
                out[i] = kind if kind != 'en' else None
            elif c == 'punct':
                out[i] = 'layout' if kind == 'layout' else None
            elif text_kind and not any(ch.isdigit() for ch in words[i]) and scores[i][text_kind] > scores[i]['en']:
                out[i] = text_kind              # acronym or CamelCase word that the model reads as Russian
        return out, text_kind

    def __call__(self, text):
        steps = getattr(self, 'steps', set(STEPS))
        if 'unicode' in steps:
            text = strip_format(text)
        if 'spaced' in steps:
            text = join_spaced(text)
        if not steps & {'fold', 'scripts'}:
            return text
        parts = re.split(r'(\s+)', text)
        words = [p for p in parts if p and not p.isspace()]
        cls = [self._token_class(w) for w in words]
        n_cyr = sum(len(_CYR.findall(w)) for w in words)
        n_lat = sum(len(_LAT.findall(w)) for w in words)
        cyr_text = n_cyr > n_lat           # mostly Cyrillic: Latin look-alike words are folded back
        kinds, text_kind = self._decide(words, cls)
        if cyr_text:
            text_kind = None
        if 'scripts' not in steps:
            kinds, text_kind = [None] * len(words), None
        fold = 'fold' in steps
        res, k, prev = [], 0, ''
        for p in parts:
            if not p or p.isspace():
                res.append(p)
                continue
            kind, c = kinds[k], cls[k]
            near_cyr = cls[k - 1:k] == ['cyr'] or cls[k + 1:k + 2] == ['cyr']
            letters = [ch for ch in p if ch.isalpha()]
            starts_sentence = not prev or prev[-1] in '.!?:\n'
            lone_ok = near_cyr and (p.islower() or (starts_sentence and p.isalpha() and cls[k + 1:k + 2] == ['cyr']))
            if (fold and cyr_text and c in ('word', 'short') and not any(ch.isdigit() for ch in p)
                    and all(ch in _LAT2CYR for ch in letters)
                    and (len(letters) > 1 or lone_ok)):
                p = ''.join(_LAT2CYR.get(ch, ch) for ch in p)   # 'co' -> 'со'; a lone capital (B) stays
            elif kind == 'layout':
                p = unlayout(p)
            elif kind == 'translit':
                p = untranslit(p)
            elif text_kind == 'layout' and c != 'cyr':
                # English word or number in a layout text: fix punctuation only
                p = ''.join(ch if ch.isalnum() else _EN2RU.get(ch, ch) for ch in p)
            elif fold and cyr_text and p == '0' and near_cyr:
                p = 'о'                                 # the preposition 'о' written as a zero
            q = fold_mixed(p) if fold else p
            if q != p and p[:1] in _DIGIT2CYR and starts_sentence:
                q = q[:1].upper() + q[1:]               # '3адача' at the start of a sentence -> 'Задача'
            res.append(q)
            prev, k = q, k + 1
        return ''.join(res)
