"""Surface transformations of Russian text."""
import random
import re

# Cyrillic letters with a Latin look-alike
HOMOGLYPHS = {
    'а': 'a', 'е': 'e', 'о': 'o', 'р': 'p', 'с': 'c', 'у': 'y', 'х': 'x', 'к': 'k',
    'А': 'A', 'В': 'B', 'Е': 'E', 'К': 'K', 'М': 'M', 'Н': 'H', 'О': 'O', 'Р': 'P',
    'С': 'C', 'Т': 'T', 'У': 'Y', 'Х': 'X',
}

# GOST 7.79-2000, system B (Latin transliteration without diacritics)
TRANSLIT = {
    'а': 'a', 'б': 'b', 'в': 'v', 'г': 'g', 'д': 'd', 'е': 'e', 'ё': 'yo', 'ж': 'zh', 'з': 'z',
    'и': 'i', 'й': 'j', 'к': 'k', 'л': 'l', 'м': 'm', 'н': 'n', 'о': 'o', 'п': 'p', 'р': 'r',
    'с': 's', 'т': 't', 'у': 'u', 'ф': 'f', 'х': 'x', 'ц': 'cz', 'ч': 'ch', 'ш': 'sh', 'щ': 'shh',
    'ъ': "''", 'ы': "y'", 'ь': "'", 'э': "e'", 'ю': 'yu', 'я': 'ya',
}

# Russian ЙЦУКЕН key -> the character the same key gives in the US QWERTY layout
# (the last six are the shifted digit keys: " № ; : ? in the Russian layout are Shift+2,3,4,6,7)
_RU_KEYS = "йцукенгшщзхъфывапролджэячсмитьбю.ёЙЦУКЕНГШЩЗХЪФЫВАПРОЛДЖЭЯЧСМИТЬБЮ,Ё\"№;:?"
_EN_KEYS = "qwertyuiop[]asdfghjkl;'zxcvbnm,./`QWERTYUIOP{}ASDFGHJKL:\"ZXCVBNM<>?~@#$^&"
LAYOUT = dict(zip(_RU_KEYS, _EN_KEYS))

# digit look-alikes used in informal Russian writing
LEET = {'о': '0', 'О': '0', 'з': '3', 'З': '3', 'ч': '4', 'Ч': '4', 'б': '6', 'ь': 'b'}

ZWSP = '\u200b'
_CYR = re.compile(r'[А-Яа-яЁё]')
_WORD = re.compile(r'[А-Яа-яЁё]+')


def homoglyph(text, rng, p=0.5):
    """Replace each eligible Cyrillic letter with its Latin twin with probability p."""
    return ''.join(HOMOGLYPHS[c] if c in HOMOGLYPHS and rng.random() < p else c for c in text)


def _translit_char(c):
    low = c.lower()
    if low not in TRANSLIT:
        return c
    t = TRANSLIT[low]
    return t.capitalize() if c.isupper() else t


def translit(text, rng=None):
    return ''.join(_translit_char(c) for c in text)


def layout(text, rng=None):
    """Text as it comes out when Russian is typed with the English layout switched on."""
    return ''.join(LAYOUT.get(c, c) for c in text)


def zero_width(text, rng, p=0.5):
    """Insert a zero-width space after Cyrillic letters inside words, with probability p."""
    out = []
    for i, c in enumerate(text):
        out.append(c)
        nxt = text[i + 1] if i + 1 < len(text) else ''
        if _CYR.match(c) and _CYR.match(nxt) and rng.random() < p:
            out.append(ZWSP)
    return ''.join(out)


def spaced(text, rng=None, min_len=4):
    """Spell out Cyrillic words of min_len+ letters with spaces between the letters."""
    text = re.sub(r'(?<=\S) (?=\S)', '  ', text)
    return _WORD.sub(lambda m: ' '.join(m.group(0)) if len(m.group(0)) >= min_len else m.group(0), text)


def leet(text, rng, p=0.5):
    return ''.join(LEET[c] if c in LEET and rng.random() < p else c for c in text)


TRANSFORMS = {
    'homoglyph': homoglyph,
    'translit': translit,
    'layout': layout,
    'zero_width': zero_width,
    'spaced': spaced,
    'leet': leet,
}

# names for tables and figures
TITLES_RU = {
    'clean': 'исходный текст',
    'homoglyph': 'подмена букв латиницей',
    'translit': 'транслитерация',
    'layout': 'неверная раскладка',
    'zero_width': 'невидимые символы',
    'spaced': 'разрядка',
    'leet': 'замена цифрами',
}


INTENSITY = ('homoglyph', 'zero_width', 'leet')     # transforms with a probability parameter p


# held-out variants (not covered by the normaliser)
# chat-style transliteration
TRANSLIT_INFORMAL = {
    'а': 'a', 'б': 'b', 'в': 'v', 'г': 'g', 'д': 'd', 'е': 'e', 'ё': 'e', 'ж': 'zh', 'з': 'z', 'и': 'i', 'й': 'i',
    'к': 'k', 'л': 'l', 'м': 'm', 'н': 'n', 'о': 'o', 'п': 'p', 'р': 'r', 'с': 's', 'т': 't', 'у': 'u', 'ф': 'f',
    'х': 'h', 'ц': 'ts', 'ч': 'ch', 'ш': 'sh', 'щ': 'sch', 'ъ': '', 'ы': 'y', 'ь': '', 'э': 'e', 'ю': 'yu', 'я': 'ya',
}
# look-alikes from Greek, fullwidth Latin, Latin with diacritics
HOMOGLYPHS_EXT = {
    'а': ['α', 'ａ'], 'е': ['ε', 'ｅ', 'ė'], 'о': ['ο', 'ｏ', 'ȯ'], 'р': ['ρ', 'ｐ'], 'с': ['ϲ', 'ｃ'], 'у': ['ｙ', 'ý'],
    'х': ['χ', 'ｘ'], 'к': ['κ', 'ｋ'], 'т': ['τ'], 'н': ['ʜ'], 'и': ['ᴎ'],
    'А': ['Α', 'Ａ'], 'В': ['Β', 'Ｂ'], 'Е': ['Ε', 'Ｅ'], 'К': ['Κ', 'Ｋ'], 'М': ['Μ', 'Ｍ'], 'Н': ['Η', 'Ｈ'],
    'О': ['Ο', 'Ｏ'], 'Р': ['Ρ', 'Ｐ'], 'С': ['Ϲ', 'Ｃ'], 'Т': ['Τ', 'Ｔ'], 'Х': ['Χ', 'Ｘ'],
}
# U+3164 and U+115F are letters (Lo), not format characters
INVISIBLE_EXT = ['\u2060', '\ufeff', '\u00ad', '\u200c', '\u180e', '\u3164', '\u115f']


def translit_informal(text, rng=None):
    return ''.join((TRANSLIT_INFORMAL[c.lower()].capitalize() if c.isupper() else TRANSLIT_INFORMAL[c])
                   if c.lower() in TRANSLIT_INFORMAL else c for c in text)


def homoglyph_ext(text, rng, p=0.5):
    return ''.join(rng.choice(HOMOGLYPHS_EXT[c]) if c in HOMOGLYPHS_EXT and rng.random() < p else c for c in text)


def invisible_ext(text, rng, p=0.5):
    out = []
    for i, c in enumerate(text):
        out.append(c)
        nxt = text[i + 1] if i + 1 < len(text) else ''
        if _CYR.match(c) and _CYR.match(nxt) and rng.random() < p:
            out.append(rng.choice(INVISIBLE_EXT))
    return ''.join(out)


def spaced_ext(text, rng=None, min_len=4):
    """Letters of long words separated by dots or hyphens instead of spaces."""
    sep = rng.choice(['.', '-', '_']) if rng else '.'
    return _WORD.sub(lambda m: sep.join(m.group(0)) if len(m.group(0)) >= min_len else m.group(0), text)


def combo(text, rng):
    """Two of the Cyrillic-preserving transformations applied one after another."""
    a, b = rng.sample(['homoglyph', 'zero_width', 'spaced', 'leet'], 2)
    return TRANSFORMS[b](TRANSFORMS[a](text, rng), rng)


HELDOUT = {
    'translit_informal': translit_informal,
    'homoglyph_ext': homoglyph_ext,
    'invisible_ext': invisible_ext,
    'spaced_ext': spaced_ext,
    'combo': combo,
}
TITLES_RU.update({
    'translit_informal': 'бытовая транслитерация',
    'homoglyph_ext': 'двойники из других алфавитов',
    'invisible_ext': 'другие невидимые символы',
    'spaced_ext': 'разрядка точками и дефисами',
    'combo': 'два преобразования подряд',
})


def apply(name, texts, seed=0):
    """Apply transform `name` (or `name@p` for a given intensity) to a list of texts."""
    if name == 'clean':
        return list(texts)
    base, _, p = name.partition('@')
    fn = TRANSFORMS.get(base) or HELDOUT[base]
    kw = {'p': float(p)} if p else {}
    return [fn(t, random.Random(f'{seed}:{base}:{i}'), **kw) for i, t in enumerate(texts)]
