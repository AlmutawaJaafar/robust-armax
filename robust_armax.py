"""
robust_armax.py  --  frozen v3 estimators for the ARMAX paper.

Contains
    two_stage_v3   : bug-fixed two-stage estimator (paper Algorithm 1)
    pa_pem         : propagation-aware robust PEM (new Stage 3)

CHANGELOG vs proposed_method.py (v2).  Each item is a behavioural change;
BUG-n are defects, CHG-n are deliberate design changes.

BUG-1  stage2_robust_ma L362-368 computed the RETURNED innovations from the
       ORIGINAL (uncleaned, still-contaminated) residuals.  Outlier energy
       therefore re-entered through the IIR recursion after all the cleaning
       work, contaminating xi_hat globally.  Any downstream use of xi_hat
       (e.g. a robust sigma^2) is then corrupted -- this is what made the
       analytic debiasing diverge in Diagnostic 4.
       FIX: return innovations computed from resid_clean.

BUG-2  Best-solution tracking compared Huber losses evaluated against a
       DIFFERENT Phi_ma at each outer iteration (Phi_ma is rebuilt from the
       current xi_hat), so the losses are not comparable.  Empirically it
       selected a strictly worse iterate in 4/4 diagnostic runs (k*=5,7,9,3
       instead of the converged one).
       FIX: removed.  Return the converged iterate.

BUG-3  The n_iter argument of stage2_robust_ma was dead: the outer loop was
       hard-coded `for outer in range(8)`.  Any sensitivity sweep over K2 was
       silently a no-op.
       FIX: honour K2.

BUG-4  Stage-2 used start=r while Stage-1 residuals begin at max(p,q).  When
       max(p,q) > r (e.g. the DaISy ARMAX(3,2,2) fit) the first rows of the MA
       regression were structural zeros never filled by Stage 1, i.e.
       fabricated data.
       FIX: start2 = max(stage1_start, r).

BUG-5  Stage-1 seeded the Huber threshold from compute_mad(y_resp), the MAD of
       the RESPONSE rather than of a residual, inflating delta_H on the first
       iteration.
       FIX: seed from the OLS residual.

CHG-1  The undocumented floors max(1.345*s, 1.0) / max(1.345*s, 0.5) on
       delta_H are now a single explicit parameter delta_floor (default 0.0 =
       no floor), so the estimator matches the paper's delta_H = 1.345 s_hat.

CHG-2  sigma^2 estimates are computed over CLEAN indices only.

Deliberately NOT changed (documented open issues, not bugs):
  * Stage-1 detection still uses residuals from THRESHOLDED regressors
    (review issue B7).  Diagnostic 2 showed the numerical effect is small
    (0.2895 vs 0.2593 at n=500, identical by n=8000), so we leave the
    estimator as published and treat B7 as a theory-side caveat.
  * omega_0, tau_phi exponent, window radius 10: unchanged pending the
    tuning study.
"""

import numpy as np
from scipy.signal import lfilter
from data_generation import build_armax_regressor
from proposed_method import (threshold_regressor, compute_mad, irls_huber,
                             huber_loss, adaptive_threshold)


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------

def prune_to_leaders(detected, p, residuals=None):
    """Drop AR-propagated echoes from a detected set.

    A single output outlier at t is detected at t AND at t+1,...,t+p, because
    y~_t enters the ARX regressor rows t+1,...,t+p through the AR lags.  The
    raw detected set therefore has |O_hat| = (p+1)|O|, and its (p+r+1)-closure
    has cardinality (2p+r+1)|O| -- 40% larger than Proposition 1's population
    bound (p+r+1)|O| for ARMAX(2,2,2).

    Rule: group the detected indices into maximal runs with consecutive gaps
    <= p, and keep from each run BOTH its earliest index and the index with
    the LARGEST |residual| (see the comment at the union below for why both).
    With residuals=None only the earliest index is kept; stage1 takes that
    branch when ar_gain_ok() fails.

    Keeping only the EARLIEST index of each run is not robust:
    a single false positive at t-1, with t a true outlier, makes t-1 the run
    leader and suppresses t entirely.  Adversarially injecting one false
    positive before each true outlier destroys that rule completely (100% of
    true outliers missed at every n tested), while the largest-residual rule
    recovers O exactly (0 misses, 0 false positives).  The reason is a
    magnitude separation: a direct outlier has |e_hat| >= (3/4) sqrt(n)
    delta_min under Assumption 10, its AR echoes at most (1/4) sqrt(n)
    delta_min, and statistical false positives only O(n^{1/4}).
    """
    det = np.sort(np.asarray(detected, dtype=int))
    if len(det) == 0:
        return det
    if residuals is None:                       # fall back to earliest
        keep = []
        for t in det:
            if not any(0 < t - s <= p for s in keep):
                keep.append(int(t))
        return np.array(keep, dtype=int)
    runs = [[int(det[0])]]
    for t in det[1:]:
        if t - runs[-1][-1] <= p:
            runs[-1].append(int(t))
        else:
            runs.append([int(t)])
    # Keep BOTH the earliest index and the largest-residual index of each run.
    # Neither alone is safe:
    #   * earliest-only fails when a false positive lands just before a true
    #     outlier (it becomes the run leader and the true outlier is dropped);
    #   * largest-only fails when Assumption 10 (sum|a_i| <= delta_min/4M) is
    #     violated, since then an AR echo can exceed the direct outlier.  The
    #     DaISy dryer has sum|a_i| = 3.63 against a required 0.25, and
    #     largest-only degrades two-stage prediction MSE there by 3-4x.
    # Their union contains the true outlier in both regimes and costs at most
    # one extra index per run (they coincide whenever Assumption 10 holds).
    keep = set()
    for run in runs:
        keep.add(run[0])
        keep.add(run[int(np.argmax([abs(residuals[i]) for i in run]))])
    return np.array(sorted(keep), dtype=int)


def ar_gain_ok(theta_arx, p, margin=1.0):
    """Is the AR gain small enough for echo pruning to be sound?

    Pruning identifies the direct outlier within a run by residual magnitude,
    which requires the direct outlier to dominate its own AR echoes -- i.e.
    Assumption 10, sum|a_i| <= delta_min/(4M).  With delta_min and M unknown
    in practice we use the checkable proxy sum|a_hat_i| < margin: below it the
    echo coefficients shrink the outlier, above it they can amplify it and the
    run maximum may be an echo rather than the outlier.

    The DaISy dryer has sum|a_hat_i| = 3.63, so pruning is disabled there;
    enabling it degrades two-stage prediction MSE from 0.0115 to 0.0387 at 5%
    contamination.  The synthetic system of the paper has 0.80 and pruning is
    enabled, where it restores the (p+r+1) closure factor.
    """
    return float(np.abs(np.asarray(theta_arx)[:p]).sum()) < margin


def propagation_closure(detected, p, r, n):
    """{t, ..., t+p+r} for each detected t  (Proposition 1's empirical set)."""
    s = set()
    for t in detected:
        for dt in range(0, p + r + 1):
            if t + dt < n:
                s.add(int(t + dt))
    return s


def _sigma_clean(resid, closure, lo, n):
    """Robust scale over clean indices only (CHG-2)."""
    idx = [t for t in range(lo, n) if t not in closure]
    if len(idx) < 10:
        idx = list(range(lo, n))
    return compute_mad(resid[idx])


# ----------------------------------------------------------------------
# Stage 1
# ----------------------------------------------------------------------

def lad_init(Phi, y_resp):
    """LAD (L1) fit on the thresholded pair, by linear programming.

    Retained for the initialiser comparison reported in the paper; it is NOT
    the default.  See the note on init= in stage1 for why 'huber' is.
    """
    from scipy.optimize import linprog
    m, dd = Phi.shape
    # min sum(u+v) s.t. Phi theta + u - v = y, u,v >= 0
    cost = np.concatenate([np.zeros(dd), np.ones(2 * m)])
    A_eq = np.hstack([Phi, np.eye(m), -np.eye(m)])
    bounds = [(None, None)] * dd + [(0, None)] * (2 * m)
    try:
        res = linprog(cost, A_eq=A_eq, b_eq=y_resp, bounds=bounds,
                      method='highs')
        if res.success and np.all(np.isfinite(res.x[:dd])):
            return np.asarray(res.x[:dd], float)
    except Exception:
        pass
    # If the LP fails there is no initialiser guarantee; fall back to OLS
    # rather than returning nothing, and let the caller proceed.
    return np.linalg.lstsq(Phi, y_resp, rcond=None)[0]


def stage1(y_tilde, u, p, q, K1=4, omega_0=0.01, C0=2.0, delta=0.05,
           delta_floor=0.0, verbose=False, init='huber', trace=None):
    """Propagation-aware reweighted Huber ARX regression.

    init: initialiser for theta^(0).  Default 'huber' -- one unweighted
    Huber-IRLS pass on the thresholded pair.  The reason is an assumption of
    the detection lemma, not accuracy: that lemma needs
    ||theta^(0) - theta*_arx||_2 <= delta_init with delta_init = O(1), and OLS
    does not supply it under sqrt(n)-scaled outliers.  Measured initial error
    on the nominal ARMAX(2,2,2) design at 5% contamination (6 paired seeds):

        n            500      2000      8000    log-log slope
        'ols'      2.050     2.468     1.846       -0.038  (large, unstable)
        'lad'      0.686     0.723     0.746       +0.030  (stable)
        'huber'    0.537     0.538     0.541       +0.003  (stable, tightest)

    (20 paired seeds.  An earlier 6-seed run suggested OLS grows with n;
    it does not -- it is simply ~4x larger and fluctuates by +-15%.)

    'huber' was chosen over 'lad' after measuring all three.  It gives the
    flattest and smallest radius, and unlike 'lad' it costs nothing: on the
    DaISy benchmark at 5% contamination 'lad' raised the mean by 18% and the
    Monte-Carlo s.e. by 6.6x (two of twenty replications degrading 1.5-2.5x),
    whereas 'huber' moves the mean 2.3% with the s.e. unchanged.  Timing per
    run: ols 0.0089 s, huber 0.0096 s, lad 0.0316 s.

    On the synthetic designs the initialiser washes out entirely -- the K1
    reweighting passes converge to the same point, final estimates agreeing to
    4e-6 with identical detected sets -- so no accuracy table changes.
    """
    n = len(y_tilde)
    d_arx = p + q + 1
    Phi, y_resp_raw, start = build_armax_regressor(y_tilde, u, p, q, r=0, e=None)
    n_eff = len(y_resp_raw)

    # B4/B7 fix.  tau_phi must NOT grow with n: with the old
    # (n_eff/log d)^{1/4} the covariance-deviation term
    # omega_0 (p+1) eps tau_phi^2 diverges as sqrt(n) and Theorem 1's RSC
    # step fails.  Balancing the truncation remainder O(K^4/tau^2) against
    # the contamination term gives the constant tau* below.
    # And the PAIR (y_t, phi_t) is scaled by the same s_t, not phi alone:
    # scaling phi only leaves the residual e_t + (1-s_t) phi_t^T theta*,
    # a systematic error on high-leverage rows that also drives detection.
    K4, eps_nom = 3.0, 0.05
    tau_phi = (K4 / max(omega_0 * eps_nom, 1e-12)) ** 0.25
    s_row = np.minimum(1.0, tau_phi / np.maximum(
        np.linalg.norm(Phi, axis=1), 1e-12))
    Phi_th = Phi * s_row[:, None]
    y_resp = y_resp_raw * s_row

    if init == 'lad':
        theta = lad_init(Phi_th, y_resp)                    # bounded delta_init
    elif init == 'huber':
        _t0 = np.linalg.lstsq(Phi_th, y_resp, rcond=None)[0]
        _s0 = compute_mad(y_resp - Phi_th @ _t0)
        theta = irls_huber(Phi_th, y_resp, max(1.345 * _s0, 1e-9),
                           np.ones(n_eff), theta_init=_t0)
    else:
        theta = np.linalg.lstsq(Phi_th, y_resp, rcond=None)[0]
    s_hat = compute_mad(y_resp - Phi_th @ theta)            # BUG-5 fix
    weights = np.ones(n_eff)
    detected = np.array([], dtype=int)

    for k in range(K1):
        resid = y_resp - Phi_th @ theta
        n_dw = int(np.sum(weights < 0.5))
        trim = min(0.4, 1.5 * n_dw / n_eff) if n_dw > 0 else 0.0
        s_hat = compute_mad(resid, trim_fraction=trim)

        c_out = max(adaptive_threshold(n_eff, d_arx, delta=delta, C0=C0), 3.0)
        detected = np.where(np.abs(resid) > c_out * s_hat)[0]

        if ar_gain_ok(theta, p):                          # L4: drop AR echoes
            detected = prune_to_leaders(detected, p, resid)
        else:                                              # high AR gain: unsafe
            detected = prune_to_leaders(detected, p)       # earliest-index only
        prop = set()
        for t in detected:                                   # Stage 1: factor p+1
            for dt in range(0, p + 1):
                if t + dt < n_eff:
                    prop.add(int(t + dt))

        weights = np.ones(n_eff)
        for t in prop:
            weights[t] = omega_0

        if trace is not None:
            trace.append((np.asarray(detected, int).copy(),
                          weights.copy(), float(s_hat)))
        dH = max(1.345 * s_hat, delta_floor)                  # CHG-1
        theta = irls_huber(Phi_th, y_resp, dH, weights, theta_init=theta)
        if verbose:
            print(f"    S1 it{k+1}: det={len(detected)} s={s_hat:.3f} "
                  f"|th|={np.linalg.norm(theta):.4f}")

    resid_full = np.zeros(n)
    resid_full[start:] = y_resp_raw - Phi @ theta            # raw scale
    return theta, resid_full, np.asarray(detected, int) + start, start


# ----------------------------------------------------------------------
# Stage 2
# ----------------------------------------------------------------------

def clean_residuals(resid, closure, lo, n, r=0, delta=0.05,
                    window=10, min_clean=None):
    """Replace residuals on the propagation closure by a local median.

    The fallback to the global median must trigger on the DE-INTERLEAVED
    effective sample size, not on the raw neighbour count.  The clean
    residuals are r-dependent (e_t = C*(q) xi_t), so a window of m
    neighbours supplies only floor(m/(r+1)) effectively independent
    observations.  With the old hard-coded rule (m >= 3) and r = 2 the
    effective size is floor(3/3) = 1: the "local median" is a single
    observation, whose concentration bound is vacuous, yet the fallback
    never fires.  The trigger below requires

        floor(m/(r+1)) >= C log((r+1)/delta),

    which is what a 1-delta guarantee at fixed precision actually needs
    (paper, Lemma 1).  For r = 2, delta = 0.05 the formula below gives
    min_clean = ceil(3 * log(60)) = ceil(12.283) = 13, the value the
    paper reports; results produced before this trigger was introduced
    used the hard-coded m >= 3 and are not reproducible with it.
    """
    if min_clean is None:
        m_eff_req = max(1.0, np.log(max(r + 1, 2) / max(delta, 1e-12)))
        min_clean = int(np.ceil((r + 1) * m_eff_req))
    out = resid.copy()
    clean_idx = [t for t in range(lo, n) if t not in closure]
    if not clean_idx:
        return out
    gmed = np.median(resid[clean_idx])
    for t in sorted(closure):
        if t < lo:
            continue
        nb = [resid[s] for s in range(max(lo, t - window), min(n, t + window + 1))
              if s not in closure]
        out[t] = np.median(nb) if len(nb) >= min_clean else gmed
    return out


def project_invertible(c, margin=0.90):
    """Shrink the MA roots of C(z;c) inside |z| < margin.

    Without this projection the damped Stage-2 update can return a c whose
    C(z;c) has roots on or outside the unit circle, making the innovation
    recursion xi_t = rc_t - sum_j c_j xi_{t-j} explosive.

    On the margin: measuring ||D Phi|| across MA root radii (paper, Sec. 7.6,
    10 replications) contraction holds in EVERY replication up to radius
    0.85, fails in every replication from 0.92, and is marginal at 0.90.
    The default 0.90 is therefore the onset of measured failure, not the
    radius below which contraction was verified without exception -- that is
    0.85.  A practitioner who wants the Stage-2 guarantee to hold in every
    replication should pass inv_margin=0.85; note that intermediate iterates
    under misspecified MA order do reach into [0.85, 0.90), so 0.85 is not a
    free change (see probe_margin.py).
    """
    c = np.asarray(c, float)
    if c.size == 0:
        return c
    rts = np.roots(np.concatenate(([1.0], c)))
    if rts.size == 0:
        return c
    rad = float(np.max(np.abs(rts)))
    if not np.isfinite(rad) or rad < margin:
        return c
    lam = 0.999 * margin / max(rad, 1e-12)
    return c * lam ** np.arange(1, c.size + 1)


def stage2(resid, r, detected, p, start1, K2=8, omega_0=0.01, alpha=0.7,
           delta_floor=0.0, tol=1e-10, inv_margin=0.90, verbose=False):
    n = len(resid)
    closure = propagation_closure(detected, p, r, n)
    lo = max(start1, r)                                      # BUG-4 fix
    rc = clean_residuals(resid, closure, lo, n, r=r)

    xi = rc.copy()
    c_hat = np.zeros(r)

    for k in range(K2):                                      # BUG-3 fix
        n_eff = n - lo
        Phi_ma = np.zeros((n_eff, r))
        for t in range(n_eff):
            idx = t + lo
            for j in range(r):
                Phi_ma[t, j] = xi[idx - 1 - j]
        e_resp = rc[lo:]

        # Same constant level as the ARX side (paper Eq. tau-ma): a level
        # growing with n makes the Step-6 contamination term diverge as
        # n^{1/4} and Theorem 2 vacuous.
        K4, eps_nom = 3.0, 0.05
        tau = (K4 / max(omega_0 * eps_nom, 1e-12)) ** 0.25
        Phi_th = threshold_regressor(Phi_ma, tau)

        w = np.ones(n_eff)
        for t in closure:
            if lo <= t < n:
                w[t - lo] = omega_0

        s = _sigma_clean(e_resp - Phi_th @ c_hat,
                         {t - lo for t in closure if lo <= t < n}, 0, n_eff)
        dH = max(1.345 * s, delta_floor)

        c_cand = irls_huber(Phi_th, e_resp, dH, w, theta_init=c_hat)
        c_new = alpha * c_cand + (1 - alpha) * c_hat         # BUG-2: no tracking
        # Keep C(z;c) invertible with the margin on which contraction was
        # verified.  Applied AFTER damping, so the projected point is what the
        # next innovation recursion and the next regressor are built from.
        c_new = project_invertible(c_new, margin=inv_margin)

        xi = rc.copy()
        for t in range(lo, n):
            v = 0.0
            for j in range(r):
                v += c_new[j] * xi[t - 1 - j]
            xi[t] = rc[t] - v

        if verbose:
            print(f"    S2 it{k+1}: c={np.round(c_new,4)}")
        if np.linalg.norm(c_new - c_hat) < tol:
            c_hat = c_new
            break
        c_hat = c_new

    return c_hat, xi                                          # BUG-1: xi from rc


def two_stage_v3(y_tilde, u, p, q, r, K1=4, K2=8, omega_0=0.01, C0=2.0,
                 alpha=0.7, verbose=False, init='huber', inv_margin=0.90):
    th, resid, det, start1 = stage1(y_tilde, u, p, q, K1=K1,
                                    omega_0=omega_0, C0=C0, verbose=verbose,
                                    init=init)
    c_hat, xi = stage2(resid, r, det, p, start1, K2=K2,
                       omega_0=omega_0, alpha=alpha, inv_margin=inv_margin,
                       verbose=verbose)
    theta = np.concatenate([th, c_hat])
    info = dict(theta_arx=th, residuals=resid, detected=det,
                closure=propagation_closure(det, p, r, len(y_tilde)),
                xi=xi, start1=start1)
    return theta, th[:p], th[p:p + q + 1], c_hat, xi, info


# ----------------------------------------------------------------------
# Stage 3: propagation-aware robust PEM
# ----------------------------------------------------------------------

def _innovations(theta, y, u, p, q, r, lo):
    """e = [A(z) y - B(z) u] / C(z), computed with lfilter (exact, fast)."""
    a = theta[:p]; b = theta[p:p + q + 1]; c = theta[p + q + 1:]
    v = lfilter(np.concatenate(([1.0], -a)), [1.0], y) - lfilter(b, [1.0], u)
    e = lfilter([1.0], np.concatenate(([1.0], c)), v)
    e[:lo] = 0.0
    return e


def _repair(y, u, theta_arx, closure, p, q, lo):
    """Model-based repair of y on the propagation closure (no IIR on raw data)."""
    yr = y.copy()
    for t in sorted(closure):
        if t < lo:
            continue
        s = 0.0
        for i in range(p):
            s += theta_arx[i] * yr[t - 1 - i]
        for j in range(q + 1):
            if t - j >= 0:
                s += theta_arx[p + j] * u[t - j]
        yr[t] = s
    return yr


def pa_pem(y_tilde, u, p, q, r, n_outer=4, omega_0=0.01, C0=2.0,
           theta_init=None, redetect=True, inv_margin=0.99, verbose=False):
    """Propagation-aware robust PEM.

    Initialised at the two-stage estimate; runs on outlier-REPAIRED data so the
    PEM innovation recursion never receives sqrt(n)-scale input; downweights the
    propagation closure; optionally re-detects from the PEM innovations each
    outer iteration (the coupled fixed point of the paper's Sec. 7 sketch).
    """
    from scipy.optimize import minimize
    n = len(y_tilde)
    d = p + q + 1 + r
    lo = max(p, q, r)

    if theta_init is None:
        theta, _, _, _, _, info = two_stage_v3(y_tilde, u, p, q, r,
                                               omega_0=omega_0, C0=C0)
        det, closure, start1 = info['detected'], info['closure'], info['start1']
    else:
        theta = np.asarray(theta_init, float).copy()
        _, resid, det, start1 = stage1(y_tilde, u, p, q, omega_0=omega_0, C0=C0)
        closure = propagation_closure(det, p, r, n)

    y_rep = _repair(y_tilde, u, theta[:p + q + 1], closure, p, q, max(start1, lo))

    for it in range(n_outer):
        w = np.ones(n)
        for t in closure:
            w[t] = omega_0
        e = _innovations(theta, y_rep, u, p, q, r, lo)
        s = _sigma_clean(e, closure, lo, n)
        dH = 1.345 * max(s, 1e-8)

        def obj(par):
            cc = par[p + q + 1:]
            if r > 0 and np.max(np.abs(
                    np.roots(np.concatenate(([1.0], cc))))) >= inv_margin:
                return 1e12
            aa = par[:p]
            if p > 0 and np.max(np.abs(
                    np.roots(np.concatenate(([1.0], -aa))))) >= inv_margin:
                return 1e12
            ee = _innovations(par, y_rep, u, p, q, r, lo)
            return float(np.sum(w[lo:] * huber_loss(ee[lo:], dH)))

        res = minimize(obj, theta, method='Powell',
                       options={'maxiter': 20000, 'xtol': 1e-8, 'ftol': 1e-10})
        if np.isfinite(res.fun) and res.fun < 1e11:
            theta = res.x

        if redetect:
            # Detection MUST use a non-recursive residual on the ORIGINAL data.
            # Detecting on y_rep is circular: a repaired outlier is invisible,
            # so the closure collapses and _repair then restores the raw
            # outliers.  Detecting on 1/C(z)-filtered raw data is also wrong:
            # the IIR filter smears each sqrt(n)-outlier over all later samples
            # (paper Remark 2), destroying the finite propagation set.
            # The ARX residual e_t = y~_t - phi_t^{arx,T} theta_arx is free of
            # both defects and sharpens as theta improves.
            Phi, yr_, st_ = build_armax_regressor(y_tilde, u, p, q, r=0, e=None)
            e_det = np.zeros(n)
            e_det[st_:] = yr_ - Phi @ theta[:p + q + 1]
            s = _sigma_clean(e_det, closure, st_, n)
            c_out = max(adaptive_threshold(n, d, C0=C0), 3.0)
            det_new = np.where(np.abs(e_det) > c_out * s)[0]
            det_new = det_new[det_new >= st_]
            if ar_gain_ok(theta[:p + q + 1], p):        # same guard as Stage 1
                det_new = prune_to_leaders(det_new, p, e_det)
            else:
                det_new = prune_to_leaders(det_new, p)
            closure = propagation_closure(det_new, p, r, n)
            y_rep = _repair(y_tilde, u, theta[:p + q + 1], closure, p, q,
                            max(start1, lo))
        if verbose:
            print(f"    PEM it{it+1}: |O|={len(closure)} loss={res.fun:.2f}")

    return theta, theta[:p], theta[p:p + q + 1], theta[p + q + 1:], closure
