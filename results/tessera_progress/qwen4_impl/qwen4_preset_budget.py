"""Подбор бюджета чистого пресета qwen4 (~1 536 132 параметров).

Повторяет formula parameter_count() и PLE n-gram padded_vocab из
src/nn/config.cpp для фиксированного d_model=128 и перебирает
gdn/moe/hc/ngram_vocab_size_base. Только расчёт, без сборки.
"""
import bisect

TARGET = 1536132
SIEVE_N = 200000
_sieve = bytearray(b"\x01") * (SIEVE_N + 1)
_sieve[0:2] = b"\x00\x00"
for _i in range(2, int(SIEVE_N ** 0.5) + 1):
    if _sieve[_i]:
        _sieve[_i * _i::_i] = b"\x00" * (((SIEVE_N - _i * _i) // _i) + 1)
_primes = [i for i in range(2, SIEVE_N + 1) if _sieve[i]]
_prime_cache = {}


def nth_prime_after(start, count):
    """То же, что find_nth_prime_after(start, count): count-е простое > start."""
    idx = bisect.bisect_right(_primes, start)
    return _primes[idx + count - 1]


def padded_vocab(base, divisor=512, ngram_size=3, heads_per_ngram=8):
    heads = (ngram_size - 1) * heads_per_ngram
    sizes = [nth_prime_after(base - 1, h + 1) for h in range(heads)]
    total = sum(sizes)
    return ((total + divisor - 1) // divisor) * divisor, sizes, total


def fixed_params(gdn_hd, nk, nv, n_e, h, lr):
    vocab, d, n_heads, n_kv, head_dim = 1024, 128, 4, 2, 32
    total = 2 * vocab * d
    key_dim = nk * gdn_hd
    val_dim = nv * gdn_hd
    conv_dim = 2 * key_dim + val_dim
    gdn_layer = (d * conv_dim + d * val_dim + 2 * d * nv + val_dim * d +
                 conv_dim * 4 + 2 * nv + gdn_hd)
    q_out = n_heads * head_dim * 2
    full_layer = (d * q_out + (n_heads * head_dim) * d +
                  d * (n_kv * head_dim) * 2 + 2 * head_dim)
    hc_dim = 4 * d
    hc_layer2 = 2 * (hc_dim + hc_dim * lr + lr * hc_dim + hc_dim * 4)
    hc_final = hc_dim + hc_dim * lr + lr * hc_dim
    sh = h
    moe_layer = n_e * 3 * d * h + d * n_e + 3 * d * sh + d
    ple_other = 128 * hc_dim + 128 * d + 3 * hc_dim + hc_dim * 4
    fixed = (total + 3 * gdn_layer + full_layer + 4 * hc_layer2 + hc_final +
             4 * moe_layer + ple_other)
    return {
        "fixed": fixed,
        "embed": total,
        "gdn": 3 * gdn_layer,
        "gdn_layer": gdn_layer,
        "full": full_layer,
        "hc": 4 * hc_layer2 + hc_final,
        "moe": 4 * moe_layer,
        "moe_layer": moe_layer,
        "ple_other": ple_other,
    }


def best_base_for_padded(target_padded):
    """Бинарный поиск base, дающего padded == target_padded (или ближайший)."""
    lo, hi = 2, 100000
    while lo < hi:
        mid = (lo + hi) // 2
        pv, _, _ = padded_vocab(mid)
        if pv < target_padded:
            lo = mid + 1
        else:
            hi = mid
    best = None
    for base in range(max(2, lo - 100), lo + 100):
        pv, _, raw = padded_vocab(base)
        diff = abs(pv - target_padded)
        if best is None or diff < best[0]:
            best = (diff, base, pv, raw)
    return best[1], best[2], best[3]


def main():
    results = []
    for gdn_hd in (16, 32):
        for nk in (2, 4, 8):
            nv = nk * 2
            for n_e in (4, 6, 8):
                for h in range(8, 97, 4):
                    for lr in (8, 16, 24, 32):
                        fp = fixed_params(gdn_hd, nk, nv, n_e, h, lr)
                        need = TARGET - fp["fixed"]
                        if need <= 0:
                            continue
                        target_padded = round(need / 8 / 512) * 512
                        if target_padded <= 0:
                            continue
                        base, pv, raw = best_base_for_padded(target_padded)
                        total = fp["fixed"] + pv * 8
                        results.append((abs(total - TARGET), total, base, pv,
                                        gdn_hd, nk, nv, n_e, h, lr, fp))
    results.sort(key=lambda x: (x[0], x[1]))
    shown = 0
    for r in results:
        diff, total, base, pv, gdn_hd, nk, nv, n_e, h, lr, fp = r
        print(f"diff={diff:5d} total={total} base={base:5d} padded={pv:5d} "
              f"gdn={gdn_hd}x{nk}/{nv} E={n_e} h={h:2d} lr={lr:2d} "
              f"tbl={pv*8} fixed={fp['fixed']}")
        shown += 1
        if shown >= 30:
            break
    print("\n== выбранный кандидат (lr=16, gdn=16x4/8, E=4, h=32) ==")
    fp = fixed_params(16, 4, 8, 4, 32, 16)
    need = TARGET - fp["fixed"]
    target_padded = round(need / 8 / 512) * 512
    base, pv, raw = best_base_for_padded(target_padded)
    print("fixed=", fp, "need=", need, "target_padded=", target_padded)
    print("base=", base, "padded=", pv, "raw_sum=", raw,
          "total=", fp["fixed"] + pv * 8)
    pv, sizes, raw = padded_vocab(base)
    print("sizes=", sizes, "sum=", raw, "padded=", pv)


if __name__ == "__main__":
    main()
