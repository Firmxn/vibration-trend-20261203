"""Vibration trend classification and onset estimation.

Reads MAKEFUN_INPUT_DIR/*.in (default /input) and writes MAKEFUN_OUTPUT_DIR/*.out
(default /output) as one UTF-8 JSON line with keys label and onset_time.
Python 3.13 standard library only; deterministic output across runs."""

import bisect
import json
import math
import os
from pathlib import Path

_CHANGE_LABELS = ("sustained_rise", "step_stable", "spike_recovery")


# Utilitas statistik tangguh dan sampling deterministik
def pct_slice(s, lo, hi, p):
    n = hi - lo
    if n <= 1:
        return s[lo]
    pos = (p / 100.0) * (n - 1)
    i = int(pos)
    j = min(i + 1, n - 1)
    return s[lo + i] + (pos - i) * (s[lo + j] - s[lo + i])


def median(xs):
    s = sorted(xs)
    return pct_slice(s, 0, len(s), 50)


def robust_scale(xs, floor=0.03, med=None):
    if not xs:
        return floor
    if med is None:
        med = median(xs)
    return max(floor, 1.4826 * median([abs(x - med) for x in xs]))


def sample_indices(n, max_n):
    if n <= max_n:
        return list(range(n))
    step = (n - 1) / float(max_n - 1)
    return [round(i * step) for i in range(max_n)]


def subsample(xs, max_n):
    return xs if len(xs) <= max_n else [xs[i] for i in sample_indices(len(xs), max_n)]


def huber_loss(yy, preds, delta, ww=None, scale=1.0):
    tot = 0.0
    hd = 0.5 * delta
    if ww is None:
        for yj, pj in zip(yy, preds):
            a = abs(yj - pj)
            tot += 0.5 * a * a if a <= delta else delta * (a - hd)
        return tot * scale
    for yj, pj, wj in zip(yy, preds, ww):
        a = abs(yj - pj)
        tot += wj * (0.5 * a * a if a <= delta else delta * (a - hd))
    return tot


def theil_sen_slope(ts, ys):
    n = len(ts)
    if n < 2:
        return 0.0
    idx = sample_indices(n, 60)
    ts = [ts[i] for i in idx]
    ys = [ys[i] for i in idx]
    m = len(ts)
    slopes = [
        (ys[j] - ys[i]) / (ts[j] - ts[i])
        for i in range(m - 1)
        for j in range(i + 1, m)
        if ts[j] - ts[i] > 1e-9
    ]
    return median(slopes) if slopes else 0.0


def mann_kendall_z(ys):
    ys = subsample(ys, 60)
    n = len(ys)
    if n < 4:
        return 0.0
    s = 0
    for i in range(n - 1):
        yi = ys[i]
        for j in range(i + 1, n):
            d = ys[j] - yi
            if d > 1e-12:
                s += 1
            elif d < -1e-12:
                s -= 1
    var_s = n * (n - 1) * (2 * n + 5) / 18.0
    if s == 0 or var_s <= 0.0:
        return 0.0
    return (s - 1.0 if s > 0 else s + 1.0) / math.sqrt(var_s)


# Tahap 1: Pisahkan pembacaan aktif dari lantai inaktif secara bertahap dari bawah ke atas
def extract_active(t, v):
    n = len(t)
    y = [math.log(x) for x in v]
    is_floor = [False] * n

    for _ in range(3):
        rem_idx = [i for i in range(n) if not is_floor[i]]
        nr = len(rem_idx)
        if nr < 6:
            break
        ry = [y[i] for i in rem_idx]
        ys = sorted(ry)

        # Kumpulkan kandidat ambang dari celah log dan lembah histogram
        cands = [
            (0.5 * (ys[k] + ys[k + 1]), ys[k + 1] - ys[k])
            for k in range(nr - 1)
            if ys[k + 1] - ys[k] >= 0.35
        ]
        span_y = ys[-1] - ys[0]
        if span_y >= 1.2 and nr >= 30:
            bw = 0.20
            nb = int(span_y / bw) + 1
            counts = [0] * nb
            y0 = ys[0]
            for val in ry:
                counts[min(nb - 1, int((val - y0) / bw))] += 1
            max_v = max(2, int(0.03 * nr))
            i = 0
            while i < nb:
                if counts[i] <= max_v:
                    j, tot = i, 0
                    while j < nb and counts[j] <= max_v and tot + counts[j] <= max_v:
                        tot += counts[j]
                        j += 1
                    width = (j - i) * bw
                    if width >= 0.60 and i > 0 and j < nb and sum(counts[:i]) >= 2 and sum(counts[j:]) >= 4:
                        cands.append((y0 + 0.5 * (i + j) * bw, width))
                    i = max(j, i + 1)
                else:
                    i += 1

        cands.sort(key=lambda x: (x[0], -x[1]))
        dedup = []
        for c, gw in cands:
            if not dedup or abs(c - dedup[-1][0]) >= 0.05:
                dedup.append((c, gw))
            elif gw > dedup[-1][1]:
                dedup[-1] = (c, gw)
        if len(dedup) > 16:
            dedup = sorted(sorted(dedup, key=lambda x: (-x[1], x[0]))[:16], key=lambda x: x[0])

        chosen_c = None
        for c, gw in dedup:
            split_k = bisect.bisect_left(ys, c)
            if split_k <= 0 or split_k >= nr:
                continue
            prev_hi = starts_hi = ry[0] >= c
            crossings = 0
            has_adj_hi = False
            for pos in range(1, nr):
                cur_hi = ry[pos] >= c
                if cur_hi and prev_hi:
                    has_adj_hi = True
                if cur_hi != prev_hi:
                    crossings += 1
                    prev_hi = cur_hi
            ends_hi = prev_hi

            if nr - split_k <= max(3, int(0.03 * nr)) and not has_adj_hi:
                continue

            med_low = pct_slice(ys, 0, split_k, 50)
            p85_low = pct_slice(ys, 0, split_k, 85)
            med_high = pct_slice(ys, split_k, nr, 50)
            p25_high = pct_slice(ys, split_k, nr, 25)
            drop = p25_high - med_low
            drop_upper = p25_high - p85_low

            if crossings >= 3:
                ok = drop >= 1.15 and (med_high - med_low) >= 1.25 and drop_upper >= 0.90
            elif crossings == 2 and starts_hi and ends_hi:
                ok = drop >= 1.00 and drop_upper >= 0.85
            elif crossings == 1 and starts_hi and not ends_hi:
                ok = drop >= 1.15 and drop_upper >= 0.95
            elif crossings == 1 and not starts_hi and ends_hi:
                ok = drop >= 1.85 and drop_upper >= 1.40 and gw >= 1.15
            elif crossings == 2 and not starts_hi and not ends_hi:
                ok = drop >= 2.00 and drop_upper >= 1.50 and gw >= 1.25
            else:
                ok = False

            if ok:
                chosen_c = c
                break

        if chosen_c is None:
            break
        for i in rem_idx:
            if y[i] < chosen_c:
                is_floor[i] = True

    # Bersihkan titik transisi spin-up/spin-down di sebelah lantai
    if any(is_floor):
        for _ in range(2):
            act_vals = sorted(y[i] for i in range(n) if not is_floor[i])
            if not act_vals:
                break
            p25_act = pct_slice(act_vals, 0, len(act_vals), 25)
            changed = False
            for i in range(n):
                if not is_floor[i] and y[i] < p25_act - 0.80:
                    if (i > 0 and is_floor[i - 1]) or (i + 1 < n and is_floor[i + 1]):
                        is_floor[i] = True
                        changed = True
            if not changed:
                break

    act_idx = [i for i in range(n) if not is_floor[i]]
    had_floor = [raw_i > 0 if k == 0 else raw_i - act_idx[k - 1] > 1 for k, raw_i in enumerate(act_idx)]
    return [t[i] for i in act_idx], [y[i] for i in act_idx], had_floor


# Tahap 3: Deteksi glitch terisolasi pada data aktif
def detect_glitches(y_act):
    m = len(y_act)
    diffs = [abs(y_act[i] - y_act[i - 1]) for i in range(1, m)]
    sigma = max(0.03, 1.4826 * median(diffs) / math.sqrt(2.0))
    thr = max(0.45, 5.5 * sigma)
    is_glitch = [False] * m

    if abs(y_act[0] - y_act[1]) > thr and abs(y_act[0] - median(y_act[1:min(m, 6)])) > thr:
        is_glitch[0] = True
    if abs(y_act[-1] - y_act[-2]) > thr and abs(y_act[-1] - median(y_act[max(0, m - 6):m - 1])) > thr:
        is_glitch[-1] = True
    for i in range(1, m - 1):
        dp = y_act[i] - y_act[i - 1]
        dn = y_act[i] - y_act[i + 1]
        if dp * dn > 0.0 and min(abs(dp), abs(dn)) > thr:
            nb = y_act[max(0, i - 3):i] + y_act[i + 1:min(m, i + 4)]
            if abs(y_act[i] - median(nb)) > thr:
                is_glitch[i] = True
    return is_glitch


# Tahap 4: Saring transien restart di tengah seri dan agregasi bin waktu
def mask_middle_restarts(t_c, y_c, restart_flags):
    mc = len(t_c)
    is_rt = [False] * mc
    rt_pos = [i for i in range(4, mc - 3) if restart_flags[i]]
    if mc > 2000 and len(rt_pos) > 120:
        return is_rt
    for i in rt_pos:
        ti = t_c[i]
        if t_c[-1] - ti < 5.0:
            continue
        pre_med = median(y_c[max(0, i - 8):i])
        s_lo = bisect.bisect_left(t_c, ti + 2.5, i, mc)
        s_hi = bisect.bisect_right(t_c, ti + 18.0, s_lo, mc)
        if s_hi - s_lo < 3:
            s_hi = min(mc, s_lo + 8)
        if s_hi - s_lo < 3:
            continue
        set_med = median(subsample(y_c[s_lo:s_hi], 60))
        if abs(set_med - pre_med) <= 0.15 and y_c[i] > pre_med + 0.12:
            j = i
            while j < mc and t_c[j] - ti <= 4.0 and y_c[j] > pre_med + 0.08:
                is_rt[j] = True
                j += 1
    return is_rt


def build_buckets(ts, ys):
    bw = 0.5 if (ts[-1] - ts[0]) <= 200.0 else 1.0
    t0 = ts[0]
    buckets = {}
    for ti, yi in zip(ts, ys):
        b = int((ti - t0) // bw)
        if b not in buckets:
            buckets[b] = ([], [])
        buckets[b][0].append(ti)
        buckets[b][1].append(yi)
    bt, by = [], []
    for b in sorted(buckets):
        bts, bys = buckets[b]
        bt.append(median(subsample(bts, 200)))
        by.append(median(subsample(bys, 200)))
    return bt, by


# Helper konfirmasi batas onset dan grid evaluasi cepat
def valid_onset_bounds(t_act):
    m = len(t_act)
    t_first, t_last = t_act[0], t_act[-1]
    t_min = next((0.5 * (t_act[k - 1] + t_act[k]) for k in range(6, m - 6) if t_act[k - 1] - t_first >= 10.0), None)
    t_max = next((0.5 * (t_act[k - 1] + t_act[k]) for k in range(m - 7, 5, -1) if t_last - t_act[k] >= 14.0), None)
    return None if (t_min is None or t_max is None or t_min > t_max) else (t_min, t_max)


def is_valid_onset(t_act, onset):
    m = len(t_act)
    idx = bisect.bisect_left(t_act, onset)
    return idx >= 6 and m - idx >= 7 and (t_act[idx - 1] - t_act[0]) >= 10.0 and (t_act[-1] - t_act[idx]) >= 14.0


def clamp_onset(t_act, onset):
    return max(t_act[0], min(t_act[-1], onset))


def make_eval_grid(bt, by, max_pts=180):
    B = len(bt)
    if B <= max_pts:
        return bt, by, 1.0
    idx = sample_indices(B, max_pts)
    return [bt[k] for k in idx], [by[k] for k in idx], B / float(max_pts)


def hybrid_grid(bt, by, ev_t, ev_y, ev_w, win_lo, win_hi):
    if len(bt) <= 260:
        return bt, by, None
    t_lo, t_hi = bt[win_lo], bt[win_hi]
    ht, hy, hw = [], [], []
    for tj, yj in zip(ev_t, ev_y):
        if tj < t_lo:
            ht.append(tj)
            hy.append(yj)
            hw.append(ev_w)
    for j in range(win_lo, win_hi + 1):
        ht.append(bt[j])
        hy.append(by[j])
        hw.append(1.0)
    for tj, yj in zip(ev_t, ev_y):
        if tj > t_hi:
            ht.append(tj)
            hy.append(yj)
            hw.append(ev_w)
    return ht, hy, hw


def coarse_grid(i_lo, i_hi, B):
    n_cand = i_hi - i_lo + 1
    max_c = 45 if B > 250 else 65
    if n_cand <= max_c:
        return list(range(i_lo, i_hi + 1)), 1
    idx = sorted(set(i_lo + k for k in sample_indices(n_cand, max_c)))
    return idx, max(1, n_cand // (max_c - 1))


def zoom_refine(bt, by, ev_t, ev_y, ev_w, i_lo, i_hi, c_stride, t_min, t_max, cands, top_k, eval_fn, expand_fn):
    B = len(bt)
    cands.sort(key=lambda x: x[0])
    med_cands = cands[:top_k]
    rad = 8
    if c_stride > 6:
        m_step = max(1, c_stride // 6)
        zoomed = []
        for _, ct0, cparam in med_cands:
            j0 = bisect.bisect_left(bt, ct0)
            for j in range(max(i_lo, j0 - c_stride), min(i_hi, j0 + c_stride) + 1, m_step):
                t0 = 0.5 * (bt[j - 1] + bt[j])
                if t_min <= t0 <= t_max:
                    res = eval_fn(t0, cparam, ev_t, ev_y, None)
                    if res is not None:
                        zoomed.append((res[0], t0, cparam))
        if zoomed:
            zoomed.sort(key=lambda x: x[0])
            med_cands = zoomed[:top_k]
        rad = max(8, m_step + 2)

    best_f = None
    checked = set()
    for _, ct0, cparam in med_cands:
        j0 = bisect.bisect_left(bt, ct0)
        lo, hi = max(i_lo, j0 - rad), min(i_hi, j0 + rad)
        ht, hy, hw = hybrid_grid(bt, by, ev_t, ev_y, ev_w, max(0, lo - 4), min(B - 1, hi + 4))
        for j in range(lo, hi + 1):
            t0 = 0.5 * (bt[j - 1] + bt[j])
            if not (t_min <= t0 <= t_max):
                continue
            for param, key in expand_fn(t0, cparam):
                if key in checked:
                    continue
                checked.add(key)
                res = eval_fn(t0, param, ht, hy, hw)
                if res is not None and (best_f is None or res[0] < best_f[0]):
                    best_f = res
    return best_f


def prefer_complex(l_simple, l_complex, B, ratio_thr):
    bic_gain = B * math.log(max(l_simple, 1e-12) / max(l_complex, 1e-12))
    return l_complex < ratio_thr * l_simple and bic_gain > 12.0


# Fit model step_stable (tajam atau ramp terbatas [t0, t1])
def fit_step_model(bt, by, t_min, t_max, delta):
    B = len(bt)
    i_lo, i_hi = max(2, bisect.bisect_left(bt, t_min)), min(B - 2, bisect.bisect_right(bt, t_max))
    if i_lo > i_hi:
        return None
    ev_t, ev_y, ev_w = make_eval_grid(bt, by, 180)
    t_end = bt[-1]
    ramp_lens = (0.0, 1.0, 3.0, 6.0, 12.0, 20.0, 35.0)

    def max_ramp_at(t0):
        post_span = t_end - t0
        return max(0.0, post_span - max(7.0, 0.30 * post_span))

    def eval_step(t0, rl, tt, yy, ww):
        t1 = t0 + rl
        nn = len(tt)
        k0, k1 = bisect.bisect_left(tt, t0), bisect.bisect_left(tt, t1)
        if k0 < 2 or nn - k1 < 3:
            return None
        ek0, ek1 = bisect.bisect_left(ev_t, t0), bisect.bisect_left(ev_t, t1)
        if ek0 < 2 or len(ev_t) - ek1 < 3:
            c0, c1 = median(yy[:k0]), median(yy[k1:])
        else:
            c0, c1 = median(ev_y[:ek0]), median(ev_y[ek1:])
        if c1 <= c0:
            return None
        dc = c1 - c0
        preds = [
            c0 if tj <= t0 else (c1 if tj >= t1 or rl <= 1e-9 else c0 + dc * (tj - t0) / rl)
            for tj in tt
        ]
        loss = huber_loss(yy, preds, delta, ww, ev_w if (ww is None and tt is ev_t) else 1.0)
        return loss, t0, t1, c0, c1

    coarse_idx, c_stride = coarse_grid(i_lo, i_hi, B)
    abrupt_cands, ramp_cands = [], []
    for idx in coarse_idx:
        t0 = 0.5 * (bt[idx - 1] + bt[idx])
        if not (t_min <= t0 <= t_max):
            continue
        mr = max_ramp_at(t0)
        for rl in ramp_lens:
            if rl > mr + 1e-9:
                continue
            res = eval_step(t0, rl, ev_t, ev_y, None)
            if res is not None:
                (abrupt_cands if rl <= 1e-9 else ramp_cands).append((res[0], t0, rl))

    if not abrupt_cands and not ramp_cands:
        return None

    def expand_abrupt(t0, _):
        return [(0.0, (round(t0, 3), 0.0))]

    def expand_ramp(t0, rl_base):
        mr = max_ramp_at(t0)
        rls = sorted(set([rl_base, max(1.0, rl_base - 2.0), rl_base + 2.0, max(1.0, rl_base * 0.5), rl_base * 1.5]))
        return [(rl, (round(t0, 3), round(rl, 2))) for rl in rls if rl <= mr + 1e-9]

    best_ab = zoom_refine(bt, by, ev_t, ev_y, ev_w, i_lo, i_hi, c_stride, t_min, t_max, abrupt_cands, 3, eval_step, expand_abrupt) if abrupt_cands else None
    best_rm = zoom_refine(bt, by, ev_t, ev_y, ev_w, i_lo, i_hi, c_stride, t_min, t_max, ramp_cands, 3, eval_step, expand_ramp) if ramp_cands else None
    if best_ab is None:
        return best_rm
    if best_rm is None:
        return best_ab
    return best_rm if prefer_complex(best_ab[0], best_rm[0], B, 0.75) else best_ab


# Fit model sustained_rise (linier log, linier amplitudo, melambat sqrt, dan dua tahap)
def fit_rise_model(bt, by, t_min, t_max, delta):
    B = len(bt)
    i_lo, i_hi = max(2, bisect.bisect_left(bt, t_min)), min(B - 2, bisect.bisect_right(bt, t_max))
    if i_lo > i_hi:
        return None
    ev_t, ev_y, ev_w = make_eval_grid(bt, by, 180)
    t_end = bt[-1]

    def eval_hinge(t0, shape, tt, yy, ww):
        nn = len(tt)
        k0 = bisect.bisect_left(tt, t0)
        span_post = t_end - t0
        if k0 < 2 or nn - k0 < 4 or span_post < 14.0:
            return None
        ek0 = bisect.bisect_left(ev_t, t0)
        et_s, ey_s, ek_s = (tt, yy, k0) if (ek0 < 2 or len(ev_t) - ek0 < 4) else (ev_t, ev_y, ek0)
        c0 = median(ey_s[:ek_s])
        sc = ev_w if (ww is None and tt is ev_t) else 1.0

        if shape in ("lin_y", "lin_v", "sqrt_y"):
            v0 = math.exp(c0) if shape == "lin_v" else 0.0
            if shape == "lin_y":
                rs = [(ey_s[j] - c0) / (et_s[j] - t0) for j in range(ek_s, len(et_s)) if et_s[j] - t0 > 0.15 * span_post]
            elif shape == "lin_v":
                rs = [(math.exp(ey_s[j]) - v0) / (et_s[j] - t0) for j in range(ek_s, len(et_s)) if et_s[j] - t0 > 0.15 * span_post]
            else:
                rs = [(ey_s[j] - c0) / math.sqrt(et_s[j] - t0) for j in range(ek_s, len(et_s)) if et_s[j] - t0 > 0.15 * span_post]
            if not rs:
                return None
            p0 = median(rs)
            if p0 <= 0.0:
                return None
            best_l, best_p = None, p0
            for mult in (0.75, 0.88, 1.0, 1.12, 1.25):
                pm = p0 * mult
                if shape == "lin_y":
                    preds = [c0 if j < k0 else c0 + pm * (tt[j] - t0) for j in range(nn)]
                elif shape == "lin_v":
                    preds = [c0 if j < k0 else math.log(v0 + pm * (tt[j] - t0)) for j in range(nn)]
                else:
                    preds = [c0 if j < k0 else c0 + pm * math.sqrt(tt[j] - t0) for j in range(nn)]
                loss = huber_loss(yy, preds, delta, ww, sc)
                if best_l is None or loss < best_l:
                    best_l, best_p = loss, pm
            if shape == "lin_y":
                end_val = c0 + best_p * span_post
            elif shape == "lin_v":
                end_val = math.log(v0 + best_p * span_post)
            else:
                end_val = c0 + best_p * math.sqrt(span_post)
            return best_l, t0, c0, end_val

        # Bentuk dua tahap
        t_mid = t0 + shape * span_post
        ekm = bisect.bisect_left(et_s, t_mid)
        if ekm - ek_s < 2 or len(et_s) - ekm < 3:
            return None
        sp1, sp2 = t_mid - t0, t_end - t_mid
        rs1 = [(ey_s[j] - c0) / (et_s[j] - t0) for j in range(ek_s, ekm) if et_s[j] - t0 > 0.20 * sp1]
        if not rs1:
            return None
        m1 = median(rs1)
        if m1 <= 0.0:
            return None
        cm = c0 + m1 * sp1
        rs2 = [(ey_s[j] - cm) / (et_s[j] - t_mid) for j in range(ekm, len(et_s)) if et_s[j] - t_mid > 0.20 * sp2]
        if not rs2:
            return None
        m2 = median(rs2)
        if m2 <= 0.0:
            return None
        preds = [
            c0 if tj <= t0 else (c0 + m1 * (tj - t0) if tj <= t_mid else cm + m2 * (tj - t_mid))
            for tj in tt
        ]
        return huber_loss(yy, preds, delta, ww, sc), t0, c0, cm + m2 * sp2

    coarse_idx, c_stride = coarse_grid(i_lo, i_hi, B)
    cands_1s, cands_2s = [], []
    for idx in coarse_idx:
        t0 = 0.5 * (bt[idx - 1] + bt[idx])
        if not (t_min <= t0 <= t_max):
            continue
        for sh in ("lin_y", "lin_v", "sqrt_y"):
            res = eval_hinge(t0, sh, ev_t, ev_y, None)
            if res is not None:
                cands_1s.append((res[0], t0, sh))
        for sh in (0.35, 0.50, 0.65):
            res = eval_hinge(t0, sh, ev_t, ev_y, None)
            if res is not None:
                cands_2s.append((res[0], t0, sh))

    if not cands_1s and not cands_2s:
        return None

    def expand_same(t0, sh):
        return [(sh, (round(t0, 3), sh))]

    best_1s = zoom_refine(bt, by, ev_t, ev_y, ev_w, i_lo, i_hi, c_stride, t_min, t_max, cands_1s, 4, eval_hinge, expand_same) if cands_1s else None
    best_2s = zoom_refine(bt, by, ev_t, ev_y, ev_w, i_lo, i_hi, c_stride, t_min, t_max, cands_2s, 4, eval_hinge, expand_same) if cands_2s else None
    if best_1s is None:
        return best_2s
    if best_2s is None:
        return best_1s
    return best_2s if prefer_complex(best_1s[0], best_2s[0], B, 0.72) else best_1s


# Deteksi spike_recovery secara tangguh
def detect_spike_recovery(t_act, t_c, y_c, restart_flags, bt, by, delta):
    B, mc = len(bt), len(t_c)
    if B < 6:
        return None

    y_sorted = sorted(by)
    base_est = pct_slice(y_sorted, 0, B, 35)
    peak_est = max(min(by[j], by[j + 1]) for j in range(B - 1))
    if peak_est - base_est < 0.22:
        return None

    ev_t, ev_y, ev_w = make_eval_grid(bt, by, 220)
    best_spike = None

    for frac in (0.28, 0.40, 0.52, 0.65):
        thr = base_est + frac * (peak_est - base_est)
        segs = []
        i = 0
        while i < B:
            if by[i] >= thr:
                j = i
                while j + 1 < B and (
                    by[j + 1] >= thr or (j + 2 < B and by[j + 2] >= thr and bt[j + 2] - bt[j] <= 4.0)
                ):
                    j += 1
                if j > i or (bt[j] - bt[i]) >= 1.0:
                    segs.append((i, j))
                i = j + 1
            else:
                i += 1

        segs_eval = sorted(sorted(segs, key=lambda ab: (-max(by[ab[0]:ab[1] + 1]), ab[0]))[:15]) if len(segs) > 20 else segs

        for a, b in segs_eval:
            if a < 2 or b >= B - 2:
                continue
            c_pre_b = median(subsample(by[:a], 200))
            c_ep_b = median(subsample(by[a:b + 1], 100))
            if c_ep_b <= c_pre_b + 0.18:
                continue
            mid_thr = c_pre_b + 0.45 * (c_ep_b - c_pre_b)

            r_start = max(1, bisect.bisect_left(t_c, bt[a]))
            while r_start > 1 and t_c[r_start - 1] >= bt[max(0, a - 2)] - 1.0 and y_c[r_start - 1] >= mid_thr:
                r_start -= 1
            while r_start < mc - 1 and y_c[r_start] < mid_thr and t_c[r_start] <= bt[b]:
                r_start += 1

            r_end = min(mc - 2, bisect.bisect_right(t_c, bt[b]) - 1)
            while r_end + 1 < mc - 1 and t_c[r_end + 1] <= bt[min(B - 1, b + 2)] + 1.0 and y_c[r_end + 1] >= mid_thr:
                r_end += 1
            while r_end > r_start and y_c[r_end] < mid_thr:
                r_end -= 1

            # Perhalus awal spike ke titik keberangkatan pertama di atas baseline
            k_pre_tmp = bisect.bisect_left(bt, t_c[r_start])
            if k_pre_tmp >= 3:
                pre_tmp = subsample(by[:k_pre_tmp], 200)
                c_tmp = median(pre_tmp)
                start_thr = c_tmp + max(0.10, 1.5 * robust_scale(pre_tmp, 0.035, c_tmp))
                while r_start > 1 and y_c[r_start - 1] >= start_thr and t_c[r_start] - t_c[r_start - 1] <= 5.0:
                    r_start -= 1

            ep_vals = y_c[r_start:r_end + 1]
            ep_span = t_c[r_end] - t_c[r_start]
            if len(ep_vals) < 3 or ep_span < 1.5 or mc - (r_end + 1) < 3:
                continue

            onset = t_c[r_start] if (t_c[r_start] - t_c[r_start - 1]) <= 2.0 else 0.5 * (t_c[r_start - 1] + t_c[r_start])
            if not is_valid_onset(t_act, onset):
                continue

            k_pre, k_rec = bisect.bisect_left(bt, onset), bisect.bisect_right(bt, t_c[r_end])
            if k_pre < 3 or B - k_rec < 2:
                continue

            pre_b = subsample(by[:k_pre], 240)
            rec_b = subsample(by[k_rec:], 240)
            c_pre = median(pre_b)
            s_pre = robust_scale(pre_b, 0.035, c_pre)
            ep_s = sorted(subsample(ep_vals, 240))
            c_ep = pct_slice(ep_s, 0, len(ep_s), 50)
            c_ep_p75 = pct_slice(ep_s, 0, len(ep_s), 75)
            c_rec = median(rec_b)
            c_rec_tail = median(rec_b[len(rec_b) // 2:])

            elev = c_ep - c_pre
            rec_drop = c_ep - c_rec_tail
            if elev <= 0.0:
                continue
            rec_frac = rec_drop / elev

            if elev < max(0.22, 2.5 * s_pre) or (c_ep_p75 - c_pre) < max(0.30, 3.2 * s_pre):
                continue
            if rec_frac < 0.52 or rec_drop < max(0.18, 2.0 * s_pre):
                continue
            if elev * math.sqrt(max(2.0, min(float(len(ep_vals)), ep_span))) / s_pre < 4.0:
                continue

            # Tolak transien restart atau rezim operasi berulang
            if restart_flags[r_start] and ep_span <= 4.0 and ep_vals[0] >= max(ep_vals) - 0.05 and ep_vals[-1] < ep_vals[0] - 0.12:
                continue
            high_lvl = c_pre + 0.65 * elev
            if sum(1 for val in pre_b if val >= high_lvl) / len(pre_b) >= 0.15:
                continue
            if any(
                (ob < a - 1 or oa > b + 1)
                and median(subsample(by[oa:ob + 1], 60)) >= high_lvl
                and (ob - oa + 1 >= 2 or bt[ob] - bt[oa] >= 1.5)
                for oa, ob in segs_eval
            ):
                continue

            tt, yy, sc = (bt, by, 1.0) if B <= 300 else (ev_t, ev_y, ev_w)
            preds = [c_pre if tj < onset else (c_ep if tj <= t_c[r_end] else c_rec) for tj in tt]
            loss = huber_loss(yy, preds, delta, None, sc)
            if best_spike is None or loss < best_spike[0]:
                best_spike = (loss, onset, rec_frac)

    return best_spike


# Pinpoint onset presisi untuk sustained_rise dan step_stable pada pembacaan aktif bersih
def refine_rise_onset(t_act, t_c, y_c, t0_mod):
    mc = len(t_c)
    post_span = t_c[-1] - t0_mod
    pre_end = bisect.bisect_left(t_c, t0_mod - 3.0)
    if pre_end < 6:
        pre_end = bisect.bisect_left(t_c, t0_mod)
    if pre_end < 4:
        return clamp_onset(t_act, t0_mod)

    c_all = median(subsample(y_c[:pre_end], 500))
    pre_rec = y_c[max(0, pre_end - 12):pre_end]
    c_rec = median(pre_rec)
    c_base = max(c_all, c_rec)
    s_loc = robust_scale(pre_rec, 0.03, c_rec)
    thr = c_base + max(0.08, 1.3 * s_loc)
    hi_thr = c_base + max(0.14, 2.0 * s_loc)

    lo_s = max(1, bisect.bisect_left(t_c, t0_mod - 8.0))
    hi_s = min(mc - 3, bisect.bisect_right(t_c, t0_mod + 12.0))
    stride_s = max(1, (hi_s - lo_s) // 400)
    k_anchor = next(
        (k for k in range(lo_s, hi_s + 1, stride_s)
         if mc - k >= 3 and y_c[k] > thr and median(y_c[k:min(mc, k + 5)]) > hi_thr),
        None,
    )
    if k_anchor is None:
        return clamp_onset(t_act, t0_mod)

    k = k_anchor
    min_t = t0_mod - max(10.0, 0.15 * post_span)
    while k > 1 and t_c[k - 1] >= min_t:
        if y_c[k - 1] > thr:
            k -= 1
        elif (
            k >= 2
            and y_c[k - 2] > thr
            and y_c[k - 1] > c_base + 0.5 * (thr - c_base)
            and (t_c[k] - t_c[k - 2]) <= 2.5
        ):
            k -= 1
        else:
            break

    cand = 0.5 * (t_c[k - 1] + t_c[k])
    if is_valid_onset(t_act, cand) and abs(cand - t0_mod) <= max(12.0, 0.25 * post_span):
        return clamp_onset(t_act, cand)
    return clamp_onset(t_act, t0_mod)


def refine_step_onset(t_act, t_c, y_c, t0, t1, c0, c1):
    mc = len(t_c)
    if t1 - t0 > 2.0:
        return clamp_onset(t_act, t0)
    lo = max(1, bisect.bisect_left(t_c, t0 - 6.0))
    hi = min(mc - 1, bisect.bisect_right(t_c, t0 + 6.0))
    if lo > hi:
        return clamp_onset(t_act, t0)
    w_lo, w_hi = max(0, lo - 4), min(mc, hi + 5)
    cost = sum(abs(y_c[i] - (c0 if i < lo else c1)) for i in range(w_lo, w_hi))
    best_cost, best_onset = None, t0
    for k in range(lo, hi + 1):
        if k > lo:
            yk = y_c[k - 1]
            cost += abs(yk - c0) - abs(yk - c1)
        cand = 0.5 * (t_c[k - 1] + t_c[k])
        if is_valid_onset(t_act, cand) and (best_cost is None or cost < best_cost):
            best_cost, best_onset = cost, cand
    return clamp_onset(t_act, best_onset)


# Tahap akhir: Cek Aturan C (keberangkatan naik baru di ujung akhir < 7 hari, 2..5 titik)
def check_rule_c(t_act, y_act, is_glitch, had_floor_before):
    m = len(t_act)
    if m < 15 or (t_act[-1] - t_act[0]) < 14.0:
        return False
    clean_idx = [i for i in range(m) if not is_glitch[i]]
    mc = len(clean_idx)
    if mc < 8:
        return False

    t_last = t_act[-1]
    dt_med = median([t_act[i] - t_act[i - 1] for i in range(1, m)])

    for k in range(5, 1, -1):
        if mc - k < 6:
            continue
        i_first = clean_idx[-k]
        if i_first <= 0 or (t_last - 0.5 * (t_act[i_first - 1] + t_act[i_first])) >= 7.0:
            continue

        pre_full = [y_act[i] for i in clean_idx[:-k]]
        pre_vals = subsample(pre_full, 1200)
        tail_vals = [y_act[i] for i in clean_idx[-k:]]
        pre_s = sorted(pre_vals)
        b_med = pct_slice(pre_s, 0, len(pre_s), 50)
        b_ref = max(b_med, median(pre_full[-min(len(pre_full), 20):]))
        b_scale = robust_scale(pre_vals, 0.04, b_med)
        b_p90 = pct_slice(pre_s, 0, len(pre_s), 90)

        min_thr = b_ref + max(0.18, 2.5 * b_scale)
        tail_med = median(tail_vals)
        if min(tail_vals) <= min_thr or tail_med <= b_ref + max(0.25, 3.5 * b_scale):
            continue
        if y_act[clean_idx[-k - 1]] > min_thr:
            return False

        pre_high = sum(1 for v in pre_vals if v >= tail_med - 0.12)
        if pre_high >= 3 and (pre_high / len(pre_vals) >= 0.10 or tail_med <= b_p90 + 0.10):
            continue

        is_rt_tail = had_floor_before[i_first] or (t_act[i_first] - t_act[i_first - 1]) >= max(5.0, 4.0 * dt_med)
        if is_rt_tail and (tail_vals[-1] < tail_vals[0] - 0.02 or tail_vals[-1] < max(tail_vals) - 0.04):
            continue
        return True

    return False


# Pipeline klasifikasi utama untuk satu seri getaran
def classify_series(timestamps, values):
    # 1. Ekstraksi pembacaan aktif (membuang lantai inaktif)
    t_act, y_act, had_floor = extract_active(timestamps, values)

    # 2. Aturan A (<15 pembacaan aktif) dan Aturan B (rentang aktif <14 hari) selalu didahulukan
    active_count = len(t_act)
    if active_count < 15 or (t_act[-1] - t_act[0]) < 14.0:
        return "insufficient_data", None

    # 3. Deteksi glitch terisolasi pada data aktif
    is_glitch = detect_glitches(y_act)
    clean_pos = [i for i in range(active_count) if not is_glitch[i]]

    def tail_or_no_change():
        return ("insufficient_data", None) if check_rule_c(t_act, y_act, is_glitch, had_floor) else ("no_change", None)

    if len(clean_pos) < 6:
        return tail_or_no_change()

    t_c = [t_act[i] for i in clean_pos]
    y_c = [y_act[i] for i in clean_pos]

    # Tandai kandidat restart (setelah lantai inaktif atau jeda panjang)
    dt_med = median([t_c[i] - t_c[i - 1] for i in range(1, len(t_c))])
    gap_thr = max(5.0, 4.0 * dt_med)
    restart_flags = [False] + [
        any(had_floor[k] for k in range(clean_pos[i - 1] + 1, clean_pos[i] + 1)) or (t_c[i] - t_c[i - 1]) >= gap_thr
        for i in range(1, len(t_c))
    ]

    # 4. Saring transien restart di tengah seri dan bangun bin waktu
    is_rt = mask_middle_restarts(t_c, y_c, restart_flags)
    t_mod = [t_c[i] for i in range(len(t_c)) if not is_rt[i]]
    y_mod = [y_c[i] for i in range(len(y_c)) if not is_rt[i]]
    if len(t_mod) < 10:
        t_mod, y_mod = t_c, y_c

    bt, by = build_buckets(t_mod, y_mod)
    B = len(bt)

    # 5. Cek batas onset yang memenuhi syarat konfirmasi
    bounds = valid_onset_bounds(t_act)
    if bounds is None or B < 6:
        return tail_or_no_change()
    t_min, t_max = bounds

    b_diffs = [abs(by[j] - by[j - 1]) for j in range(1, B)]
    s_local = max(0.03, 1.4826 * median(b_diffs) / math.sqrt(2.0))
    delta = max(0.06, 2.0 * s_local)

    c_flat = median(by)
    L0 = huber_loss(by, [c_flat] * B, delta)
    if L0 <= 1e-12:
        return tail_or_no_change()

    # 6. Evaluasi ketiga hipotesis perubahan terkonfirmasi
    step_fit = fit_step_model(bt, by, t_min, t_max, delta)
    rise_fit = fit_rise_model(bt, by, t_min, t_max, delta)
    spike_fit = detect_spike_recovery(t_act, t_c, y_c, restart_flags, bt, by, delta)

    pers_valid, pers_label, pers_onset, pers_loss = False, None, None, L0
    if step_fit is not None or rise_fit is not None:
        s_loss = step_fit[0] if step_fit is not None else float("inf")
        r_loss = rise_fit[0] if rise_fit is not None else float("inf")
        r2_pers = 1.0 - min(s_loss, r_loss) / L0

        ref_t0 = step_fit[1] if s_loss <= r_loss else rise_fit[1]
        k_split = bisect.bisect_left(bt, ref_t0)
        pre_b = by[:k_split]
        post_bt, post_by = bt[k_split:], by[k_split:]

        if len(pre_b) >= 3 and len(post_by) >= 4:
            c_pre = median(pre_b)
            s_pre = robust_scale(pre_b, 0.035, c_pre)
            c_post = median(post_by)
            c_end = median(post_by[-max(3, len(post_by) // 4):])
            s_post = robust_scale(post_by, 0.035, c_post)

            post_c_idx = bisect.bisect_left(t_c, ref_t0)
            jump_mag = max(c_post - c_pre, c_end - c_pre)
            elev_t = [ti for ti, yi in zip(t_c[post_c_idx:], y_c[post_c_idx:]) if yi > c_pre + 0.45 * jump_mag]
            not_tail_only = len(elev_t) >= 6 and (elev_t[-1] - elev_t[0]) >= 7.0

            pre_s = sorted(pre_b)
            pre_p90 = pct_slice(pre_s, 0, len(pre_s), 90)
            is_recurring_high = (sum(1 for val in pre_b if val >= c_post - 0.10) / len(pre_b) >= 0.20) and c_end <= pre_p90 + 0.10

            n_pre_eff = min(float(len(pre_b)), max(1.0, (bt[k_split - 1] - bt[0]) / 3.0))
            n_post_eff = min(float(len(post_by)), max(1.0, (post_bt[-1] - post_bt[0]) / 3.0))
            se = max(1e-6, math.sqrt((s_pre * s_pre) / n_pre_eff + (s_post * s_post) / n_post_eff))
            z_end, z_post = (c_end - c_pre) / se, (c_post - c_pre) / se

            t_ps, t_pe = post_bt[0], post_bt[-1]
            post_span = t_pe - t_ps
            k_late = bisect.bisect_left(post_bt, t_ps + 0.40 * post_span)
            late_t, late_y = post_bt[k_late:], post_by[k_late:]

            m_all = theil_sen_slope(post_bt, post_by)
            t_mid_p = 0.5 * (t_ps + t_pe)
            s_post_res = robust_scale([yi - (c_post + m_all * (ti - t_mid_p)) for ti, yi in zip(post_bt, post_by)], 0.03)

            late_rise = theil_sen_slope(late_t, late_y) * (late_t[-1] - late_t[0]) if len(late_t) >= 3 else 0.0
            mk_late = mann_kendall_z(late_y) if len(late_t) >= 4 else 0.0
            q2_y = [yi for ti, yi in zip(post_bt, post_by) if t_ps + 0.25 * post_span <= ti <= t_ps + 0.55 * post_span]
            q4_y = [yi for ti, yi in zip(post_bt, post_by) if ti >= t_ps + 0.75 * post_span]
            tail_gain = (median(q4_y) - median(q2_y)) if (q2_y and q4_y) else 0.0

            still_rising = late_rise >= max(0.10, 1.5 * s_post_res) and mk_late >= 1.5 and tail_gain >= max(0.08, 1.2 * s_post_res)
            flat_tail = late_rise < 0.08 or mk_late < 1.0 or tail_gain < 0.06

            plateau_flat = False
            if step_fit is not None:
                kp = bisect.bisect_left(post_bt, step_fit[2])
                plat_t, plat_y = post_bt[kp:], post_by[kp:]
                if len(plat_t) >= 4 and (plat_t[-1] - plat_t[0]) >= max(7.0, 0.30 * post_span):
                    plat_rise = theil_sen_slope(plat_t, plat_y) * (plat_t[-1] - plat_t[0])
                    if plat_rise < max(0.08, 1.0 * s_post_res) and mann_kendall_z(plat_y) < 1.2:
                        plateau_flat = True

            if rise_fit is not None and still_rising and not (step_fit is not None and s_loss < 0.72 * r_loss and plateau_flat):
                cand_label = "sustained_rise"
            elif step_fit is not None and (flat_tail or (s_loss <= r_loss and plateau_flat)):
                cand_label = "step_stable"
            elif rise_fit is not None and r_loss < s_loss:
                cand_label = "sustained_rise"
            else:
                cand_label = "step_stable"

            if not_tail_only and not is_recurring_high and r2_pers >= 0.25:
                if cand_label == "sustained_rise" and rise_fit is not None:
                    if max(c_end - c_pre, rise_fit[3] - rise_fit[2]) >= max(0.20, 2.8 * s_pre) and z_end >= 3.0:
                        pers_valid, pers_label, pers_loss = True, "sustained_rise", rise_fit[0]
                        pers_onset = refine_rise_onset(t_act, t_c, y_c, rise_fit[1])
                elif step_fit is not None:
                    if (step_fit[4] - step_fit[3]) >= max(0.15, 2.3 * s_pre) and max(z_post, z_end) >= 3.0:
                        pers_valid, pers_label, pers_loss = True, "step_stable", step_fit[0]
                        pers_onset = refine_step_onset(t_act, t_c, y_c, step_fit[1], step_fit[2], step_fit[3], step_fit[4])

    # Bandingkan spike_recovery melawan model persisten dan datar
    if spike_fit is not None:
        sp_loss, sp_onset, sp_rec_frac = spike_fit
        if L0 - sp_loss >= 3.0 * delta * delta:
            if not pers_valid or (sp_loss < pers_loss * 0.90 and sp_rec_frac >= 0.58):
                return "spike_recovery", round(clamp_onset(t_act, sp_onset), 6)

    if pers_valid:
        return pers_label, round(pers_onset, 6)

    return tail_or_no_change()


# Validasi masukan dan pemformatan keluaran deterministik
def _is_finite_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def validate_and_classify(raw_text):
    try:
        data = json.loads(raw_text)
    except Exception:
        return "insufficient_data", None
    if not isinstance(data, dict):
        return "insufficient_data", None
    ts, vs = data.get("timestamps"), data.get("values")
    if not isinstance(ts, list) or not isinstance(vs, list) or len(ts) != len(vs) or len(ts) < 4:
        return "insufficient_data", None

    prev_t = None
    t_in, v_in = [], []
    for ti, vi in zip(ts, vs):
        if not (_is_finite_num(ti) and _is_finite_num(vi)):
            return "insufficient_data", None
        tf, vf = float(ti), float(vi)
        if vf <= 0.0 or (prev_t is not None and tf <= prev_t):
            return "insufficient_data", None
        prev_t = tf
        t_in.append(tf)
        v_in.append(vf)

    try:
        label, onset = classify_series(t_in, v_in)
    except Exception:
        return "insufficient_data", None

    if label in _CHANGE_LABELS:
        if onset is None or not _is_finite_num(onset):
            return "insufficient_data", None
        onset = round(max(t_in[0], min(t_in[-1], float(onset))), 6)
        return label, (0.0 if onset == 0.0 else onset)
    return label, None


def format_output(label, onset):
    return json.dumps({"label": label, "onset_time": onset}, separators=(",", ":"), allow_nan=False) + "\n"


def main():
    in_dir = Path(os.environ.get("MAKEFUN_INPUT_DIR", "/input"))
    out_dir = Path(os.environ.get("MAKEFUN_OUTPUT_DIR", "/output"))
    out_dir.mkdir(parents=True, exist_ok=True)

    for in_path in sorted(in_dir.glob("*.in"), key=lambda p: p.name):
        try:
            label, onset = validate_and_classify(in_path.read_text(encoding="utf-8"))
        except Exception:
            label, onset = "insufficient_data", None
        (out_dir / f"{in_path.stem}.out").write_text(format_output(label, onset), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
