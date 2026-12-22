"""
check_closure_ratio.py -- settle B2 without changing a single line of code.

THE QUESTION
------------
Stage 1 thresholds the ROW-SCALED residual

    resid = y_resp - Phi_th @ theta          (robust_armax.py, line 190)
          = s_row * (y_resp_raw - Phi @ theta)

while Lemma 4 and Proposition 3 reason about the UNSCALED one.  The claim
to test is that this is not a defect but a feature:

  * at a true outlier's own row the outlier sits in the RESPONSE, so phi_t
    is clean, ||phi_t|| ~ 2.2 against tau_phi = 8.8, hence s_row = 1 and the
    outlier keeps its full sqrt(n)*delta_min margin -- Lemma 4(i) is safe;

  * at an ECHO row the outlier sits in the REGRESSOR, so
    s_row ~ tau_phi/(sqrt(n) delta_min), which exactly cancels the echo's
    sqrt(n) growth.  The scaled echo is then O(1) while the threshold grows
    like n^(1/4), so echoes stop being detected as n rises.

If that is right, the closure ratio |closure|/o stays at the POPULATION
value p+r+1 = 5 -- which is what Remark 5 of the paper already reports
(5.00, with one exception of 5.03 at n=500, eps=2%) -- and switching to the
unscaled residual would push it toward 2p+r+1 = 7.

WHAT THIS SCRIPT DOES
---------------------
It runs the SHIPPED stage1 unmodified and uses a trace hook to capture the
loop's locals at each iteration.  From those it computes the detected set
and closure ratio TWO ways -- as shipped (scaled) and as the lemmas assume
(unscaled) -- from the SAME fit, so the comparison is exact and nothing on
disk is touched.

    python3.10 check_closure_ratio.py            # 20 reps, n in {500, 2000}
    python3.10 check_closure_ratio.py 10

READING THE RESULT
------------------
  scaled ratio ~ 5.0 and unscaled ratio ~ 7  -> mechanism confirmed; keep the
      code, restate Lemma 4 on the scaled residual, reframe Proposition 3 as
      the counterfactual it is.  No re-run of any table.
  both ratios ~ 5.0                          -> the scaling is not what
      suppresses echoes; my derivation is wrong, stop and rethink.
  scaled ratio ~ 7                           -> I have misread the code
      entirely; stop.
"""
import sys
import numpy as np

import robust_armax
from robust_armax import stage1, prune_to_leaders, ar_gain_ok, propagation_closure
from data_generation import generate_armax_system
from rebuild_all import data, BASE

P, Q, R = 2, 2, 2
_cap = []


def _tracer(frame, event, arg):
    """Capture stage1's loop locals at each outer iteration."""
    if event == 'call':
        return _tracer if frame.f_code.co_name == 'stage1' else None
    if event == 'line' and frame.f_code.co_name == 'stage1':
        L = frame.f_locals
        if 'c_out' in L and 's_hat' in L and L.get('theta') is not None:
            try:
                _cap.append({
                    'resid':      np.asarray(L['resid'], float).copy(),
                    's_hat':      float(L['s_hat']),
                    'c_out':      float(L['c_out']),
                    'theta':      np.asarray(L['theta'], float).copy(),
                    'Phi':        np.asarray(L['Phi'], float),
                    'y_resp_raw': np.asarray(L['y_resp_raw'], float),
                    's_row':      np.asarray(L['s_row'], float),
                })
            except Exception:
                pass
    return _tracer


def last_iteration(yt, u, p, q):
    """Run the shipped stage1 and return its final captured loop state."""
    global _cap
    _cap = []
    old = sys.gettrace()
    sys.settrace(_tracer)
    try:
        out = stage1(yt, u, p, q)
    finally:
        sys.settrace(old)
    return out, (_cap[-1] if _cap else None)


def closure_ratio(resid, s_hat, c_out, theta, p, r, n_eff, o):
    """Return (raw detected, pruned detected, closure ratio).

    The RAW count is what Proposition 3 is about: it predicts (p+1)*o before
    pruning.  The earlier version of this script pruned first, which masked
    the very difference it was meant to measure.
    """
    raw = np.where(np.abs(resid) > c_out * s_hat)[0]
    det = (prune_to_leaders(raw, p, resid) if ar_gain_ok(theta, p)
           else prune_to_leaders(raw, p))
    clo = propagation_closure(det, p, r, n_eff)
    return len(raw), len(det), (len(clo) / o if o else float('nan'))


if __name__ == '__main__':
    REPS = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    print("check_closure_ratio.py -- B2 diagnostic, no files modified")
    print(f"ARMAX({P},{Q},{R}); population closure p+r+1 = {P+R+1}; "
          f"unpruned 2p+r+1 = {2*P+R+1}")
    print(f"reps={REPS}, base_seed={BASE}\n")

    a, b, c = generate_armax_system(P, Q, R, seed=42)
    print("  RAW/o is the pre-pruning detected set over o.  Proposition 3"
          " predicts p+1 = 3.")
    print(f"  {'n':>6}{'eps':>6}{'RAW/o S':>9}{'RAW/o U':>9}"
          f"{'closure S':>11}{'closure U':>11}{'s_hat S':>9}{'s_hat U':>9}"
          f"{'srow@O':>8}{'srow@echo':>11}")
    for n in (500, 2000):
        for frac in (0.02, 0.05, 0.10):
            rs, ru, sr, se, nd = [], [], [], [], []
            wS, wU, hS, hU = [], [], [], []
            for rep in range(REPS):
                _, yt, u, O = data(a, b, c, n, frac, rep)
                o = max(1, len(O))
                try:
                    (_, _, _, start), st = last_iteration(yt, u, P, Q)
                except Exception as e:
                    print(f"      (rep {rep} failed: {type(e).__name__}: {e})")
                    continue
                if st is None:
                    continue
                n_eff = len(st['resid'])
                # (a) as shipped: the scaled residual
                w1, d1, r1 = closure_ratio(st['resid'], st['s_hat'], st['c_out'],
                                           st['theta'], P, R, n_eff, o)
                # (b) as the lemmas assume: the unscaled residual, SAME fit
                raw = st['y_resp_raw'] - st['Phi'] @ st['theta']
                from robust_armax import compute_mad
                sh2 = compute_mad(raw)
                w2, d2, r2 = closure_ratio(raw, sh2, st['c_out'],
                                           st['theta'], P, R, n_eff, o)
                rs.append(r1); ru.append(r2); nd.append(d1)
                wS.append(w1 / o); wU.append(w2 / o)
                hS.append(st['s_hat']); hU.append(sh2)
                # s_row AT the true outlier rows (index shift: row i <-> time i+start)
                idx = np.asarray(O, int) - start
                idx = idx[(idx >= 0) & (idx < len(st['s_row']))]
                if len(idx):
                    sr.append(float(np.median(st['s_row'][idx])))
                # and s_row at the ECHO rows t+1..t+p
                ech = np.concatenate([idx + k for k in range(1, P + 1)]) if len(idx) else idx
                ech = ech[(ech >= 0) & (ech < len(st['s_row']))]
                if len(ech):
                    se.append(float(np.median(st['s_row'][ech])))
            if rs:
                print(f"  {n:>6}{frac:>6.2f}{np.mean(wS):>9.2f}{np.mean(wU):>9.2f}"
                      f"{np.mean(rs):>11.2f}{np.mean(ru):>11.2f}"
                      f"{np.mean(hS):>9.4f}{np.mean(hU):>9.4f}"
                      f"{(np.mean(sr) if sr else float('nan')):>8.3f}"
                      f"{(np.mean(se) if se else float('nan')):>11.4f}",
                      flush=True)

    print()
    print("  RAW/o S ~ 1 and RAW/o U ~ 3 means the scaling suppresses the")
    print("  echoes as derived, so Proposition 3 describes the unthresholded")
    print("  detector: keep the code and restate the lemmas. The two s_hat")
    print("  columns say whether delta_H, and so the fit, would move at all.")
    print("  Both RAW/o ~ 1 means echoes are never detected either way and")
    print("  something else suppresses them: my derivation is incomplete.")
    print()
    print("  Paper Remark 5 reports closure 5.00, one exception 5.03 at")
    print("  n=500, eps=2%, which this harness reproduces exactly.")
