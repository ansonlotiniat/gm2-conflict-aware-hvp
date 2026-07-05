#!/usr/bin/env python3
"""Revised engine (post adversarial review).

Works at the FULL-HVP level so the non-2pi offset error (2.2e-10) is counted
exactly once: e+e- (and tau) rows carry it as a fully-correlated common
component; lattice / MUonE rows measure the full quantity natively.

Bias-structure family for the mixture model (review finding D2-F1):
  independent : cov_bias = kappa^2 * diag(b)      (each biased row its own shift)
  coherent    : cov_bias = kappa^2 * b b^T        (one shared shift)
  hierarchical: kappa^2/2 * (diag(b) + b b^T)     (half common, half private)
kappa marginalized log-uniformly on [5,100] (25 pts) as before.
"""
import itertools, json, math, os
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
INP = json.load(open(os.path.join(ROOT, "data", "inputs.json")))

OFF, OFF_E = INP["translation_1e-10"]["non2pi_offset"]
EXP, EXP_E = INP["constants_1e-11"]["a_mu_exp"]
C0, C0_E = INP["constants_1e-11"]["C_non_HVPLO"]
LAT_WP25 = INP["lattice"]["full_HVP"]["wp25_average"]
LAT_BMWDMZ = next([m["value"], m["error"]]
                  for m in INP["lattice"]["full_HVP"]["individual_totals"]
                  if m["name"] == "BMW/DMZ-24")
F_ROWS = INP["dataset_F"]["measurements"]
TAU = INP["dataset_F"]["tau"]
KAPPAS = np.exp(np.linspace(math.log(5), math.log(100), 25))


def build_rows(column="KNTW", tau=False, lattice=None, muone=None,
               cmd3_scale=1.0, off_shift=0.0):
    """Rows at full-HVP level. lattice/muone: (value, sigma) or None."""
    rows = []
    for m in F_ROWS:
        v, e = m[column]
        if m["name"] == "CMD-3":
            e *= cmd3_scale
        rows.append(dict(name=m["name"], full=v + OFF + off_shift, sigma=e,
                         off=True, doubt=True))
    if tau:
        rows.append(dict(name="TAU", full=TAU["value"] + OFF + off_shift,
                         sigma=TAU["error"], off=True, doubt=True))
    if lattice is not None:
        rows.append(dict(name="LATTICE", full=lattice[0], sigma=lattice[1],
                         off=False, doubt=False))
    if muone is not None:
        rows.append(dict(name="MUONE", full=muone[0], sigma=muone[1],
                         off=False, doubt=False))
    return rows


def base_cov(rows, extra_pairs=None):
    """diag(sigma^2) + OFF_E^2 shared among offset-carrying rows (+ rho blocks)."""
    n = len(rows)
    s = np.array([r["sigma"] for r in rows])
    off = np.array([1.0 if r["off"] else 0.0 for r in rows])
    C = np.diag(s ** 2) + OFF_E ** 2 * np.outer(off, off)
    if extra_pairs:
        names = [r["name"] for r in rows]
        for a, b, rho in extra_pairs:
            i, j = names.index(a), names.index(b)
            C[i, j] += rho * s[i] * s[j]
            C[j, i] += rho * s[i] * s[j]
    return C


def bias_cov(b, kappa, structure):
    b = np.asarray(b, float)
    if structure == "independent":
        return kappa ** 2 * np.diag(b)
    if structure == "coherent":
        return kappa ** 2 * np.outer(b, b)
    if structure == "hierarchical":
        return 0.5 * kappa ** 2 * (np.diag(b) + np.outer(b, b))
    raise ValueError(structure)


def _logml_and_post(y, S, m0, V0):
    """y ~ N(m0*1, S + V0*J); return log ML and posterior (mean, var) of mu."""
    n = len(y)
    one = np.ones(n)
    M = S + V0 * np.outer(one, one)
    logml = stats.multivariate_normal.logpdf(y, mean=m0 * one, cov=M)
    Ci = np.linalg.inv(S)
    prec = 1.0 / V0 + one @ Ci @ one
    mean = (m0 / V0 + one @ Ci @ y) / prec
    return logml, mean, 1.0 / prec


def mixture(rows, structure="independent", q=0.5, extra_pairs=None,
            kappas=KAPPAS, V0=200.0 ** 2, m0=None):
    """kappa-marginalized mixture over bias assignments of doubtable rows."""
    y = np.array([r["full"] for r in rows])
    names = [r["name"] for r in rows]
    doubt = [i for i, r in enumerate(rows) if r["doubt"]]
    C = base_cov(rows, extra_pairs)
    if m0 is None:
        m0 = float(np.mean(y))
    n = len(y)
    logws, comps, subsets = [], [], []
    for mask in itertools.product([0, 1], repeat=len(doubt)):
        b = np.zeros(n)
        for k, i in enumerate(doubt):
            b[i] = mask[k]
        nb = int(b.sum())
        logprior = nb * math.log(1 - q) + (len(doubt) - nb) * math.log(q)
        for kap in kappas:
            S = C + bias_cov(b, kap, structure)
            logml, mean, var = _logml_and_post(y, S, m0, V0)
            logws.append(logml + logprior - math.log(len(kappas)))
            comps.append((mean, var))
            subsets.append(b.astype(bool))
    logws = np.array(logws)
    logZ = float(logws.max() + math.log(np.exp(logws - logws.max()).sum()))
    w = np.exp(logws - logws.max()); w /= w.sum()
    p_sound = np.zeros(n)
    for wi, b in zip(w, subsets):
        p_sound += wi * (~b)
    mu = float(np.sum(w * np.array([c[0] for c in comps])))
    var = float(np.sum(w * np.array([c[1] + c[0] ** 2 for c in comps])) - mu ** 2)
    return dict(names=names, p_sound={names[i]: float(p_sound[i]) for i in range(n)
                                      if rows[i]["doubt"]},
                F_mean=mu, F_sd=math.sqrt(var), logZ=logZ,
                components=[(float(wi), float(c[0]), math.sqrt(c[1]))
                            for wi, c in zip(w, comps)],
                w=w, subsets=subsets)


def delta_from_components(components, qs=(0.025, 0.16, 0.5, 0.84, 0.975)):
    """Delta a_mu = EXP - C0 - 10*F; extra var = exp, C only (offset already in F)."""
    extra = EXP_E ** 2 + C0_E ** 2
    comp = [(w, EXP - C0 - 10 * m, math.sqrt((10 * s) ** 2 + extra))
            for w, m, s in components]
    mean = sum(w * m for w, m, _ in comp)
    var = sum(w * (s ** 2 + m ** 2) for w, m, s in comp) - mean ** 2
    g = np.linspace(-600, 700, 52001)
    pdf = np.zeros_like(g)
    for w, m, s in comp:
        if w > 1e-13:
            pdf += w * stats.norm.pdf(g, m, s)
    pdf /= np.trapezoid(pdf, g)
    cdf = np.cumsum(pdf); cdf /= cdf[-1]
    quant = {q: float(np.interp(q, cdf, g)) for q in qs}
    p_neg = float(np.trapezoid(pdf[g < 0], g[g < 0]))
    return dict(mean=float(mean), sd=math.sqrt(var), quantiles=quant,
                P_neg=p_neg, tail_z=float(stats.norm.isf(max(p_neg, 1e-300))))


def camps(mixres, key="CMD-3"):
    i = mixres["names"].index(key)
    out = {}
    for label, sel in (("cmd3_sound", lambda b: not b[i]),
                       ("cmd3_biased", lambda b: b[i])):
        wT = mT = vT = 0.0
        for wi, b, (_, m, s) in zip(mixres["w"], mixres["subsets"],
                                    mixres["components"]):
            if sel(b):
                wT += wi; mT += wi * m; vT += wi * (s ** 2 + m ** 2)
        if wT > 1e-12:
            mT /= wT
            out[f"P_{label}"] = float(wT)
            out[f"F_if_{label}"] = [float(mT), math.sqrt(max(vT / wT - mT ** 2, 0.0))]
    return out


def named_logml(rows, biased_names, structure, extra_pairs=None,
                kappas=KAPPAS, V0=200.0 ** 2, m0=None):
    """kappa-marginalized log ML of one named bias assignment."""
    y = np.array([r["full"] for r in rows])
    names = [r["name"] for r in rows]
    C = base_cov(rows, extra_pairs)
    if m0 is None:
        m0 = float(np.mean(y))
    b = np.array([1.0 if r["name"] in biased_names else 0.0 for r in rows])
    mls = []
    for kap in kappas:
        S = C + bias_cov(b, kap, structure)
        logml, _, _ = _logml_and_post(y, S, m0, V0)
        mls.append(logml)
    mx = max(mls)
    return mx + math.log(sum(math.exp(v - mx) for v in mls)) - math.log(len(mls))


def named_bf_rest_vs_cmd3(rows, structure, extra_pairs=None, **kw):
    """log10 BF: H_rest ('CMD-3 biased, other ee sound') vs H_cmd3 (reverse).
    tau/lattice/muone rows are held sound in both hypotheses."""
    ee = [r["name"] for r in rows if r["doubt"] and r["name"] not in ("TAU",)]
    others = [nm for nm in ee if nm != "CMD-3"]
    l1 = named_logml(rows, ["CMD-3"], structure, extra_pairs, **kw)
    l2 = named_logml(rows, others, structure, extra_pairs, **kw)
    return (l1 - l2) / math.log(10)
