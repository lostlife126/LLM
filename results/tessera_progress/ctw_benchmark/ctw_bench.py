# -*- coding: utf-8 -*-
"""Standalone statistical benchmark (KT-smoothed interpolated n-gram, CTW-family).

Измеряет, сколько val-loss на TinyShakespeare объясняется чистой статистикой
без обучения: KT-оценки n-грамм глубины 0..D с интерполяцией геометрическими
весами (семейство CTW; при успехе вторая итерация — точный CTW по битам).

Протокол-совместимо с training-скринингом:
  - токенизация: byte-level BPE проекта (data/shakespeare-1024.bpe),
    pre_tokenize правило llm-bpe (ведущий пробел + буквы/цифры/пробелы/знак);
  - split: val = последние 10% токенов;
  - метрика: первые 8*16*64 = 8192 токенов val, окна 64 без переноса контекста
    (совпадает с validation_batch() при eval_batches=8);
  - вторичные: полный val (окна 64) и полный val с непрерывным контекстом.
"""
import sys
import math
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "results", "tessera_progress", "ctw_benchmark")
K = 1024  # размер словаря
D = 4     # максимальная глубина контекста


def load_bpe(path):
    with open(path, "r", encoding="ascii") as f:
        lines = f.read().split("\n")
    assert lines[0].strip() == "llmbpe 1", repr(lines[0])
    assert lines[1].strip().startswith("merges"), repr(lines[1])
    n = int(lines[1].split()[1])
    merges = []
    for i in range(n):
        left, right = lines[2 + i].split()
        merges.append((int(left), int(right)))
    return merges


def is_space(b):
    return b in (32, 9, 10, 13, 11, 12)


def is_letter(b):
    return (97 <= b <= 122) or (65 <= b <= 90) or b >= 0x80


def is_digit(b):
    return 48 <= b <= 57


def pre_tokenize(text):
    chunks = []
    i = 0
    n = len(text)
    while i < n:
        start = i
        if text[i] == 32 and i + 1 < n and not is_space(text[i + 1]):
            i += 1  # ведущий пробел прилипает к непробельному куску
        head = text[i]
        if is_letter(head):
            j = i
            while j < n and is_letter(text[j]):
                j += 1
            chunks.append(bytes(text[start:j]))
            i = j
        elif is_digit(head):
            j = i
            while j < n and is_digit(text[j]):
                j += 1
            chunks.append(bytes(text[start:j]))
            i = j
        elif is_space(head):
            j = i
            while j < n and is_space(text[j]):
                j += 1
            chunks.append(bytes(text[start:j]))
            i = j
        else:
            chunks.append(bytes(text[start:i + 1]))
            i += 1
    return chunks


def apply_merges(chunk, merges, rank, cache):
    cached = cache.get(chunk)
    if cached is not None:
        return cached
    syms = list(chunk)
    while True:
        best = -1
        for i in range(len(syms) - 1):
            r = rank.get((syms[i], syms[i + 1]))
            if r is not None and (best < 0 or r < best):
                best = r
        if best < 0:
            break
        left, right = merges[best]
        new = 259 + best
        out = []
        i = 0
        while i < len(syms):
            if i + 1 < len(syms) and syms[i] == left and syms[i + 1] == right:
                out.append(new)
                i += 2
            else:
                out.append(syms[i])
                i += 1
        syms = out
    cache[chunk] = syms
    return syms


def tokenize(text, merges, rank):
    tokens = []
    cache = {}
    for chunk in pre_tokenize(text):
        tokens.extend(apply_merges(chunk, merges, rank, cache))
    return tokens, cache


def token_bytes_table(merges):
    tbytes = [1] * 259  # 0..255: байты; 256..258: спецтокены (в данных их нет)
    for i in (256, 257, 258):
        tbytes[i] = 0
    for rank, (left, right) in enumerate(merges):
        tbytes.append(tbytes[left] + tbytes[right])
    return tbytes


def decode(tokens, merges):
    # Round-trip проверка токенизации: decode(encode(text)) == text.
    tbytes = token_bytes_table(merges)
    out = bytearray()
    for t in tokens:
        assert 0 <= t < len(tbytes), t
        b = t
        # только байтовые токены имеют смысл; у merges token_bytes уже склеены
        out += bytes([t]) if t < 256 else bytearray()
    # Мерж-токены не являются байтами — decode напрямую через дерево:
    def bytes_of(t):
        if t < 256:
            return bytes([t])
        left, right = merges[t - 259]
        return bytes_of(left) + bytes_of(right)
    out = bytearray()
    for t in tokens:
        out += bytes_of(t)
    return bytes(out)


def build_counts(train, depths):
    # counts[d]: (ctx_tuple, tok) -> count; totals[d]: ctx_tuple -> total
    counts = [{} for _ in range(depths + 1)]
    totals = [{} for _ in range(depths + 1)]
    uni = [0] * K
    n = len(train)
    for t in range(n):
        tok = train[t]
        uni[tok] += 1
        for d in range(1, depths + 1):
            if t >= d:
                ctx = tuple(train[t - d:t])
                key = (ctx, tok)
                counts[d][key] = counts[d].get(key, 0) + 1
                totals[d][ctx] = totals[d].get(ctx, 0) + 1
    return counts, totals, uni


def kt_prob(d, ctx, x, counts, totals, uni):
    if d == 0:
        return (uni[x] + 0.5) / (sum(uni) + 0.5 * K)
    cctx = tuple(ctx[len(ctx) - d:]) if len(ctx) >= d else None
    if cctx is None:
        return None
    c = counts[d].get((cctx, x), 0)
    tot = totals[d].get(cctx, 0)
    return (c + 0.5) / (tot + 0.5 * K)


def eval_stream(tokens, start, length, counts, totals, uni, depths, w,
                tbytes, window=64):
    """Loss по блокам-окнам (по умолчанию 64) с reset контекста в начале
    каждого окна — как у модели (validation_batch не переносит контекст)."""
    total_nats = 0.0
    bits = 0.0
    nbytes = 0
    n = 0
    block = 0
    while n < length:
        take = min(window, length - n)
        ctx = []
        for j in range(take):
            x = tokens[start + n + j]
            psum = 0.0
            wsum = 0.0
            for d in range(0, depths + 1):
                p = kt_prob(d, ctx, x, counts, totals, uni)
                if p is not None:
                    psum += w[d] * p
                    wsum += w[d]
            if wsum <= 0.0:
                # Пустой контекст в начале окна: доступна только глубина 0.
                p = kt_prob(0, ctx, x, counts, totals, uni)
            else:
                p = psum / wsum
            total_nats += -math.log(p)
            bits += -math.log2(p)
            nbytes += tbytes[x]
            ctx.append(x)
            if len(ctx) > depths:
                ctx = ctx[-depths:]
        n += take
    return total_nats, bits, nbytes


def eval_continuous(tokens, start, length, counts, totals, uni, depths, w,
                    tbytes):
    """Loss с непрерывным контекстом через все окно (не протокол)."""
    total_nats = 0.0
    bits = 0.0
    nbytes = 0
    ctx = []
    for j in range(length):
        x = tokens[start + j]
        psum = 0.0
        wsum = 0.0
        for d in range(0, depths + 1):
            p = kt_prob(d, ctx, x, counts, totals, uni)
            if p is not None:
                psum += w[d] * p
                wsum += w[d]
        p = psum / wsum
        total_nats += -math.log(p)
        bits += -math.log2(p)
        nbytes += tbytes[x]
        ctx.append(x)
        if len(ctx) > depths:
            ctx = ctx[-depths:]
    return total_nats, bits, nbytes


def main():
    os.makedirs(OUT, exist_ok=True)
    merges = load_bpe(os.path.join(DATA, "shakespeare-1024.bpe"))
    rank = {(l, r): i for i, (l, r) in enumerate(merges)}
    assert 259 + len(merges) == K, (259 + len(merges), K)

    with open(os.path.join(DATA, "tinyshakespeare.txt"), "rb") as f:
        text = f.read()

    tokens, _ = tokenize(text, merges, rank)
    n = len(tokens)
    split = int(n * 0.9)
    train = tokens[:split]
    val = tokens[split:]

    # Round-trip проверка токенизации.
    assert decode(tokens, merges) == text, "tokenize/decode round-trip failed"
    assert max(tokens) < K, max(tokens)

    tbytes = token_bytes_table(merges)

    counts, totals, uni = build_counts(train, D)
    unigram_total = sum(uni)

    # Веса: геометрические 2^-d (нормируются на доступные глубины в eval).
    w = [2.0 ** (-d) for d in range(D + 1)]

    # Эмпирическая юниграмм-энтропия val (нижняя граница для наглядности).
    vuni = [0] * K
    for x in val:
        vuni[x] += 1
    vtot = len(val)
    h_uni = 0.0
    for c in vuni:
        if c > 0:
            p = c / float(vtot)
            h_uni -= p * math.log(p)

    def report(label, start, length, windowed):
        if windowed:
            total_nats, bits, nbytes = eval_stream(
                val, start, length, counts, totals, uni, D, w, tbytes)
        else:
            total_nats, bits, nbytes = eval_continuous(
                val, start, length, counts, totals, uni, D, w, tbytes)
        n_tok = length
        print("%-34s nats=%.5f  bpb=%.4f  (tokens=%d)" %
              (label, total_nats / n_tok, bits / nbytes, n_tok))
        return total_nats / n_tok, bits / nbytes

    # Поглубинные потери (одна глубина, веса one-hot) на протокольных 8192.
    print("corpus: %d tokens total, %d train, %d val; vocab=%d"
          % (n, split, len(val), K))
    print("empirical unigram entropy (val): %.5f nats" % h_uni)
    print("--- per-depth KT (8192-token protocol window, windowed) ---")
    per_depth = {}
    for d in range(D + 1):
        wd = [0.0] * (D + 1)
        wd[d] = 1.0
        total_nats, bits, nbytes = eval_stream(
            val, 0, 8192, counts, totals, uni, D, wd, tbytes)
        per_depth[d] = total_nats / 8192
        print("  depth=%d: nats=%.5f" % (d, total_nats / 8192))

    print("--- blended (geometric weights) ---")
    report("protocol 8192 (windowed)", 0, 8192, True)
    report("full val (windowed)", 0, len(val) - (len(val) % 64) -
           ((len(val) % 64) > 0 and 0 or 0), True)
    # полный val непрерывно
    report("full val (continuous)", 0, len(val), False)

    print("--- references ---")
    print("28_budget_4l_wide_hd64 screening (8 batches): 3.39141 +/- 0.00550")
    print("28_budget_4l_wide_hd64 fullval:            3.50542 +/- 0.01000")

    # Сохранение отчёта.
    lines = []
    lines.append("# CTW/KT standalone benchmark (первый замер, %s)"
                 % "23.12.2026")
    lines.append("")
    lines.append("corpus: %d tokens total, %d train, %d val; vocab=%d"
                 % (n, split, len(val), K))
    lines.append("empirical unigram entropy (val): %.5f nats" % h_uni)
    lines.append("")
    lines.append("| модель | nats/token | примечание |")
    lines.append("|---|---|---|")
    for d in range(D + 1):
        lines.append("| KT depth=%d | %.5f | протокольные 8192, окна 64 |"
                     % (d, per_depth[d]))
    p8192, bpb8192 = report("", 0, 8192, True)
    lines.append("| KT blend (2^-d) | %.5f | протокольные 8192, окна 64, bpb=%.4f |"
                 % (p8192, bpb8192))
    pfull, bpbfull = report("", 0, len(val), False)
    lines.append("| KT blend (2^-d) | %.5f | полный val, непрерывный контекст, bpb=%.4f |"
                 % (pfull, bpbfull))
    lines.append("")
    lines.append("Референсы: 28_4l screening 3.39141 ± 0.00550; fullval 3.50542 ± 0.01000.")
    with open(os.path.join(OUT, "ctw_bench_results.md"), "w",
              encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("saved: %s" % os.path.join(OUT, "ctw_bench_results.md"))


if __name__ == "__main__":
    main()
