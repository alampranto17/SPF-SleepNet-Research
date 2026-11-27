"""v2.6 post hoc checks requested by the simulated peer review (22 Nov 2026).

All checks reuse the saved runs of 20261030-1528 (no model is trained here). They are
reported separately from the prespecified verdicts; nothing here changes a criterion.

A  SWA comparators (Major 2).  Plain slow-wave activity (absolute and relative delta power)
   is evaluated with the same three references as the factor scores.  ORP-type indices and
   the SDI/OSD models are NOT computed here (see the notebook text).
B  Incremental validity (Major 1).  Does a factor, or SWA, explain anything about expert
   references AFTER the detector's own N3 logit is held fixed?  (partial Spearman within
   participants; grouped-CV AUC gain for R&K S4 vs S3 with participant bootstrap.)
C  Per-scorer DOD analysis (Major 4a).  Detector against each of the five scorers, and each
   scorer against the consensus of the other four.
D  Label-free threshold adaptation on DOD (Major 4b).  Prior matching to the training
   prevalence and Saerens EM prior estimation.  An oracle row (threshold set with target
   labels) is included only as an upper bound.
E  Class weighting (Major 4c).  full_v2 against full_nopw on every external cohort.
F  Factor redundancy inside detected N3 (Major 7).
G  Reliability against simple baselines (Major 9): AUROC and area under the risk-coverage
   curve (AURC) for error detection.

Not done here (needs new code or data): ORP-in-N3, SDI/OSD, within-recording normalisation,
C3/C4 swap, multi-seed baselines, U-Sleep.
"""
from __future__ import annotations

import os
import tempfile

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (cohen_kappa_score, f1_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import GroupKFold

from . import analysis as A
from . import posthoc as PH
from . import posthoc3 as P3
from . import scores as SC
from .data import consensus_labels
from .train import PRIMARY_VARIANT, TRAIN_COHORTS

FULL = PRIMARY_VARIANT
NOCW = "full_nopw"
DOD = ("DOD-H", "DOD-O")
SWA_COLS = {"swa_abs_logpow_delta": "logpow_delta", "swa_slow_logpow_sdelta": "logpow_sdelta",
            "swa_rel_delta": "rel_delta"}
CANDS = ["n3_logit", "rating_prior", "signal_composite", "delta_intensity", "sw_morphology",
         "spectral_dominance", "sw_time_frac", *SWA_COLS]


def _frame(corpus, run_dir):
    d = PH._frame(corpus, run_dir)
    for new, old in SWA_COLS.items():
        d[new] = corpus.feat.loc[d.idx.to_numpy(), old].to_numpy()
    return d


# ---------------------------------------------------------------------------
# A. SWA comparators
# ---------------------------------------------------------------------------
def swa_comparators(d):
    old = PH.CANDIDATES
    PH.CANDIDATES = CANDS
    try:
        return PH.within_n3_comparators(d)
    finally:
        PH.CANDIDATES = old


# ---------------------------------------------------------------------------
# B. Incremental validity
# ---------------------------------------------------------------------------
def partial_graded(d, min_epochs=10):
    """Within-participant partial Spearman of a candidate with the fraction of experts voting
    N3, holding the detector's N3 logit fixed."""
    base = d[d.all_votes_n2n3 & (d.n_raters_epoch >= 2) & d.n3_logit.notna()]
    rows = []
    for name, sub in (("all N2/N3-voted", base), ("detected N3 only", base[base.pred == 1])):
        for col in [c for c in CANDS if c != "n3_logit"]:
            raw, part = [], []
            for _, g in sub.groupby("participant"):
                if g.n3_vote_frac.nunique() < 2 or len(g) < min_epochs or g[col].isna().any():
                    continue
                if g[col].nunique() < 2 or g.n3_logit.nunique() < 2:
                    continue
                r0 = stats.spearmanr(g[col], g.n3_vote_frac)[0]
                r1 = P3._partial_spearman(g[col].to_numpy(), g.n3_vote_frac.to_numpy(),
                                          g[["n3_logit"]].to_numpy(float))[0]
                if r0 == r0 and r1 == r1:
                    raw.append(r0)
                    part.append(r1)
            if len(part) < 5:
                continue
            p = stats.wilcoxon(part, alternative="greater").pvalue
            rows.append({"epochs": name, "candidate": col, "n_participants": len(part),
                         "median_rho_unadjusted": float(np.median(raw)),
                         "median_partial_rho_given_logit": float(np.median(part)),
                         "p_one_sided_partial": float(p)})
    return pd.DataFrame(rows)


def _grouped_cv_auc(X, y, groups, seed=0):
    oof = np.full(len(y), np.nan)
    for tr, te in GroupKFold(5).split(X, y, groups):
        if len(np.unique(y[tr])) < 2:
            continue
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        lr = LogisticRegression(max_iter=2000).fit((X[tr] - mu) / sd, y[tr])
        oof[te] = lr.predict_proba((X[te] - mu) / sd)[:, 1]
    return oof


def s4_vs_s3_incremental(d, n_boot=500, seed=0):
    """CAP R&K stage 4 vs 3: AUC of the logit alone against the logit plus factors / SWA
    (participant-grouped cross-validation, participant bootstrap of the AUC gain)."""
    if "rk_code" not in d:
        return pd.DataFrame()
    sets = {"logit": ["n3_logit"],
            "logit+D+M+S": ["n3_logit", "delta_intensity", "sw_morphology", "spectral_dominance"],
            "logit+SWA(3 measures)": ["n3_logit", *SWA_COLS],
            "SWA only (3 measures)": list(SWA_COLS),
            "D+M+S only": ["delta_intensity", "sw_morphology", "spectral_dominance"]}
    cap = d[d.rk_code.isin([3, 4]) & d.n3_logit.notna()]
    rng = np.random.default_rng(seed)
    rows = []
    for name, g0 in (("all S3/S4", cap), ("S3/S4 and detected N3", cap[cap.pred == 1])):
        g0 = g0.dropna(subset=sorted({c for v in sets.values() for c in v})).reset_index(drop=True)
        y = (g0.rk_code == 4).astype(int).to_numpy()
        if len(np.unique(y)) < 2 or g0.participant.nunique() < 10:
            continue
        oofs = {k: _grouped_cv_auc(g0[v].to_numpy(float), y, g0.participant.to_numpy())
                for k, v in sets.items()}
        base = oofs["logit"]
        parts = g0.participant.to_numpy()
        idx_by = {p: np.where(parts == p)[0] for p in np.unique(parts)}
        keys = list(idx_by)
        boots = {k: [] for k in sets}
        for _ in range(n_boot):
            pick = rng.integers(0, len(keys), len(keys))
            ii = np.concatenate([idx_by[keys[i]] for i in pick])
            if len(np.unique(y[ii])) < 2:
                continue
            a0 = roc_auc_score(y[ii], base[ii])
            for k in sets:
                boots[k].append(roc_auc_score(y[ii], oofs[k][ii]) - a0)
        for k in sets:
            m = ~np.isnan(oofs[k])
            lo, hi = np.percentile(boots[k], [2.5, 97.5]) if boots[k] else (np.nan, np.nan)
            rows.append({"epochs": name, "model": k, "n_epochs": int(m.sum()),
                         "n_participants": int(g0.participant[m].nunique()),
                         "cv_auc": float(roc_auc_score(y[m], oofs[k][m])),
                         "auc_gain_vs_logit": float(roc_auc_score(y[m], oofs[k][m]) -
                                                    roc_auc_score(y[m], base[m])),
                         "gain_ci_lo": float(lo), "gain_ci_hi": float(hi)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# C. Per-scorer DOD analysis
# ---------------------------------------------------------------------------
def _prf(y, p):
    return {"f1": f1_score(y, p, zero_division=0), "precision": precision_score(y, p, zero_division=0),
            "recall": recall_score(y, p, zero_division=0),
            "kappa": cohen_kappa_score(y, p) if len(np.unique(y)) > 1 else np.nan}


def per_scorer_dod(corpus, run_dir):
    _, ext = A.load_oof(corpus, run_dir, FULL)
    pos = corpus.ep.groupby("rec").cumcount().to_numpy()
    e = ext[ext.cohort.isin(DOD)].copy()
    e["pos"] = pos[e.idx.to_numpy()]
    rows = []
    for coh, ge in e.groupby("cohort"):
        k = corpus.labels_multi[ge.rec.iloc[0]].shape[1]
        acc = {j: {"m_vs_s": ([], []), "m_vs_loo": ([], []), "h_vs_loo": ([], [])} for j in range(k)}
        for rec, g in ge.groupby("rec"):
            multi = corpus.labels_multi[rec]
            pr = g.pred.to_numpy()
            for j in range(k):
                yj = multi[g.pos.to_numpy(), j]
                others = np.delete(multi, j, axis=1)
                loo = consensus_labels(others)[g.pos.to_numpy()]
                v = yj >= 0
                acc[j]["m_vs_s"][0].append((yj[v] == 3).astype(int)); acc[j]["m_vs_s"][1].append(pr[v])
                v2 = loo >= 0
                acc[j]["m_vs_loo"][0].append((loo[v2] == 3).astype(int)); acc[j]["m_vs_loo"][1].append(pr[v2])
                v3 = v & v2
                acc[j]["h_vs_loo"][0].append((loo[v3] == 3).astype(int)); acc[j]["h_vs_loo"][1].append((yj[v3] == 3).astype(int))
        for j in range(k):
            cat = lambda key: tuple(np.concatenate(a) for a in acc[j][key])
            ys, ps = cat("m_vs_s"); yl, pl = cat("m_vs_loo"); yh, ph = cat("h_vs_loo")
            ms, ml, hl = _prf(ys, ps), _prf(yl, pl), _prf(yh, ph)
            rows.append({"cohort": coh, "scorer_index": j,
                         "model_vs_scorer_f1": ms["f1"], "model_vs_scorer_precision": ms["precision"],
                         "model_vs_scorer_recall": ms["recall"],
                         "scorer_vs_other4_consensus_f1": hl["f1"],
                         "model_vs_other4_consensus_f1": ml["f1"],
                         "model_minus_scorer_f1_vs_other4": ml["f1"] - hl["f1"],
                         "scorer_n3_rate": float(ys.mean())})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# D. Label-free threshold adaptation on DOD
# ---------------------------------------------------------------------------
def _em_prior(p, pi_s, iters=200):
    pi_t = pi_s
    for _ in range(iters):
        a, b = pi_t / pi_s * p, (1 - pi_t) / (1 - pi_s) * (1 - p)
        padj = a / (a + b + 1e-12)
        new = float(padj.mean())
        if abs(new - pi_t) < 1e-6:
            break
        pi_t = new
    return pi_t, padj


def dod_recalibration(corpus, run_dir):
    _, ext = A.load_oof(corpus, run_dir, FULL)
    ep = corpus.ep
    tr = ep[ep.cohort.isin(TRAIN_COHORTS) & ep.is_primary & (ep.label >= 0)]
    pi_train = float((tr.label == 3).mean())
    rows = []
    for coh, g in A.scored(ext)[lambda x: x.cohort.isin(DOD)].groupby("cohort"):
        y = g.y.to_numpy()
        p = (g.prob_cal if "prob_cal" in g else g.prob).to_numpy()
        prev = float(y.mean())

        def add(name, pred, **kw):
            rows.append({"cohort": coh, "method": name, "uses_target_labels": kw.pop("uses", False),
                         **_prf(y, pred), "predicted_n3_rate": float(pred.mean()),
                         "true_n3_rate": prev, **kw})
        add("as reported (fold thresholds)", g.pred.to_numpy())
        add("prior matching to training prevalence", (p >= np.quantile(p, 1 - pi_train)).astype(int),
            note=f"training prevalence {pi_train:.3f}")
        pi_t, padj = _em_prior(p, 0.5)
        add("EM prior estimate (Saerens), source prior 0.5", (padj >= 0.5).astype(int),
            note=f"estimated target prior {pi_t:.3f}")
        add("ORACLE: predicted rate = true prevalence (upper bound)",
            (p >= np.quantile(p, 1 - prev)).astype(int), uses=True)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# E. Class weighting on external cohorts
# ---------------------------------------------------------------------------
def classweight_external(corpus, run_dir):
    rows = []
    for v in (FULL, NOCW):
        oof, ext = A.load_oof(corpus, run_dir, v)
        if oof is None:
            continue
        for split, df in (("OOF", oof), ("external", ext)):
            if df is None or not len(df):
                continue
            s = A.scored(df)
            for coh, g in list(s.groupby("cohort")) + [("ALL", s)]:
                if g.y.nunique() < 2:
                    continue
                m = A.pooled_metrics(g)
                p = (g.prob_cal if "prob_cal" in g else g.prob).to_numpy()
                rows.append({"variant": v, "split": split, "cohort": coh, "n": len(g),
                             **{k: m[k] for k in ("f1", "precision", "recall", "pr_auc", "roc_auc")},
                             "predicted_n3_rate": float(g.pred.mean()), "true_n3_rate": float(g.y.mean()),
                             "ece": PH.ece(g.y.to_numpy(), p)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# F. Factor redundancy
# ---------------------------------------------------------------------------
def factor_redundancy(d, min_epochs=30):
    det = d[(d.pred == 1) & d.is_primary].dropna(subset=SC.FACTORS)
    rows = []
    for name, g in [("all", det)] + list(det.groupby("cohort")):
        if len(g) < 100:
            continue
        X = g[SC.FACTORS].to_numpy(float)
        Z = (X - X.mean(0)) / (X.std(0) + 1e-9)
        ev = np.linalg.svd(Z, compute_uv=False) ** 2
        ev = ev / ev.sum()
        rows.append({"set": name, "kind": "PCA explained variance", "pair": "PC1", "value": float(ev[0])})
        rows.append({"set": name, "kind": "PCA explained variance", "pair": "PC1+PC2", "value": float(ev[:2].sum())})
        for i, a in enumerate(SC.FACTORS):
            for b in SC.FACTORS[i + 1:]:
                pooled = stats.spearmanr(g[a], g[b])[0]
                wp = [stats.spearmanr(x[a], x[b])[0] for _, x in g.groupby("participant")
                      if len(x) >= min_epochs and x[a].nunique() > 1 and x[b].nunique() > 1]
                rows.append({"set": name, "kind": "pooled Spearman", "pair": f"{a} ~ {b}", "value": float(pooled)})
                if wp:
                    rows.append({"set": name, "kind": f"median within-participant Spearman (n={len(wp)})",
                                 "pair": f"{a} ~ {b}", "value": float(np.nanmedian(wp))})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# G. Reliability against simple baselines
# ---------------------------------------------------------------------------
def aurc(error, score):
    """Area under the risk-coverage curve (error rate as epochs are added in order of
    decreasing reliability).  Lower is better; the random-order value is the overall error rate."""
    order = np.argsort(-np.asarray(score, float), kind="stable")
    e = np.asarray(error, float)[order]
    return float((np.cumsum(e) / np.arange(1, len(e) + 1)).mean())


def reliability_baselines(corpus, run_dir):
    oof, ext = A.load_oof(corpus, run_dir, FULL)
    with tempfile.TemporaryDirectory() as tmp:
        _, _, _, rel_oof, rel_ext = A.rq6(oof, tmp, ext)
    sets = [("OOF", A.scored(oof).merge(rel_oof, on="idx"))]
    if rel_ext is not None:
        e = A.scored(ext, primary_only=False).merge(rel_ext, on="idx")
        sets += [(f"external:{c}", g) for c, g in e.groupby("cohort")]
    rows = []
    for name, g in sets:
        g, _ = A._rel_matrix(g)
        g = g.copy()
        err = (g.pred != g.y).astype(int).to_numpy()
        if err.min() == err.max():
            continue
        scores = {"confidence only": g.confidence, "MC entropy only": -g.mc_entropy,
                  "MC mutual information only": -g.mc_mi, "Mahalanobis only": -g.maha,
                  "signal-quality score only": g.qc_score_v1, "COMBINED reliability": g.reliability}
        for k, s in scores.items():
            s = np.asarray(s, float)
            rows.append({"set": name, "score": k, "n": len(g), "error_rate": float(err.mean()),
                         "error_auroc": float(roc_auc_score(err, -s)), "aurc": aurc(err, s),
                         "aurc_random_order": float(err.mean())})
        rel = g.reliability.to_numpy()
        for cut_name, cuts in (("fixed 80/95", (80, 95)),
                               ("tertiles", tuple(np.percentile(rel, [33.3, 66.7])))):
            cat = np.digitize(rel, cuts)
            for c, lab in enumerate(("low", "medium", "high")):
                m = cat == c
                if m.any():
                    rows.append({"set": name, "score": f"categories {cut_name}: {lab}", "n": int(m.sum()),
                                 "error_rate": float(err[m].mean()), "error_auroc": np.nan,
                                 "aurc": np.nan, "aurc_random_order": float(err.mean())})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
def run_all(corpus, run_dir, out_dir, log=print):
    def save(df, name):
        df.to_csv(os.path.join(out_dir, name), index=False)
        log(f"[posthoc5] wrote {name} ({len(df)} rows)")

    d = None
    try:
        d = _frame(corpus, run_dir)
    except Exception as exc:
        import traceback
        log(f"[posthoc5] score frame FAILED: {type(exc).__name__}: {exc}\n{traceback.format_exc()[-1200:]}")
    jobs = []
    if d is not None:
        jobs += [("A SWA comparators", lambda: save(swa_comparators(d), "posthoc5_a_swa_comparators.csv")),
                 ("B partial graded agreement", lambda: save(partial_graded(d), "posthoc5_b_partial_graded_given_logit.csv")),
                 ("B S4 vs S3 incremental AUC", lambda: save(s4_vs_s3_incremental(d), "posthoc5_b_s4_vs_s3_incremental.csv")),
                 ("F factor redundancy", lambda: save(factor_redundancy(d), "posthoc5_f_factor_redundancy.csv"))]
    jobs += [("C per-scorer DOD", lambda: save(per_scorer_dod(corpus, run_dir), "posthoc5_c_per_scorer_dod.csv")),
             ("D DOD label-free recalibration", lambda: save(dod_recalibration(corpus, run_dir), "posthoc5_d_dod_recalibration.csv")),
             ("E class weighting", lambda: save(classweight_external(corpus, run_dir), "posthoc5_e_class_weighting.csv")),
             ("G reliability baselines", lambda: save(reliability_baselines(corpus, run_dir), "posthoc5_g_reliability_baselines.csv"))]
    for name, fn in jobs:                      # one failing check must not hide the others
        try:
            log(f"[posthoc5] {name}")
            fn()
        except Exception as exc:
            import traceback
            log(f"[posthoc5] {name} FAILED: {type(exc).__name__}: {exc}\n{traceback.format_exc()[-1200:]}")
    log("[posthoc5] done")
