#!/usr/bin/env python3
"""Headline runs: kappa-marginalized mixture, named-hypothesis Bayes factors,
grand scenarios (ee + tau + lattice), bimodal decomposition, final Delta a_mu."""
import json, math, os, itertools
import numpy as np
from scipy import stats
import meta as M

ROOT = M.ROOT

def mixture_marg_kappa(y, cov, names, q_sound=0.5, kappas=None, always_sound=(),
                       m0=None, V0=200.0 ** 2):
    """Mixture with bias scale kappa marginalized over a log-uniform grid."""
    if kappas is None:
        kappas = np.exp(np.linspace(math.log(5), math.log(100), 25))
    y = np.asarray(y, float); n = len(y); one = np.ones(n)
    if m0 is None: m0 = float(np.mean(y))
    comps, logws, subsets = [], [], []
    for mask in itertools.product([0, 1], repeat=n):
        b = np.array(mask, bool)
        if any(names[i] in always_sound and b[i] for i in range(n)):
            continue
        k = int(b.sum())
        logprior_s = k * math.log(1 - q_sound) + (n - k) * math.log(q_sound)
        for kap in kappas:
            S = cov + np.diag(np.where(b, kap ** 2, 0.0))
            Mm = S + V0 * np.outer(one, one)
            logml = stats.multivariate_normal.logpdf(y, mean=m0 * one, cov=Mm)
            Ci = np.linalg.inv(S)
            prec = 1.0 / V0 + one @ Ci @ one
            mean = (m0 / V0 + one @ Ci @ y) / prec
            logws.append(logml + logprior_s - math.log(len(kappas)))
            comps.append((mean, 1.0 / prec))
            subsets.append(b)
    logws = np.array(logws)
    w = np.exp(logws - logws.max()); w /= w.sum()
    p_sound = np.zeros(n)
    for wi, b in zip(w, subsets):
        p_sound += wi * (~b)
    mu_mean = float(np.sum(w * np.array([c[0] for c in comps])))
    mu_var = float(np.sum(w * np.array([c[1] + c[0] ** 2 for c in comps])) - mu_mean ** 2)
    components = [(float(wi), float(c[0]), math.sqrt(c[1])) for wi, c in zip(w, comps)]
    return dict(p_sound={names[i]: float(p_sound[i]) for i in range(n)},
                mu_mean=mu_mean, mu_sd=math.sqrt(mu_var), components=components,
                w=w, subsets=subsets)

def named_logml(y, cov, biased_idx, kappa, m0, V0=200.0 ** 2):
    y = np.asarray(y, float); n = len(y); one = np.ones(n)
    b = np.zeros(n, bool); b[list(biased_idx)] = True
    S = cov + np.diag(np.where(b, kappa ** 2, 0.0))
    Mm = S + V0 * np.outer(one, one)
    return stats.multivariate_normal.logpdf(y, mean=m0 * one, cov=Mm)

def named_bf(y, cov, names, idx_cmd3, kappas=None, m0=None, V0=200.0 ** 2):
    """log10 BF: H_rest ('CMD-3 biased, rest sound') vs H_cmd3 ('rest biased')."""
    if kappas is None:
        kappas = np.exp(np.linspace(math.log(5), math.log(100), 25))
    if m0 is None: m0 = float(np.mean(y))
    n = len(y)
    others = [i for i in range(n) if i != idx_cmd3 and names[i] != "LATTICE" and names[i] != "TAU"]
    ml_rest = [named_logml(y, cov, [idx_cmd3], k, m0, V0) for k in kappas]
    ml_cmd3 = [named_logml(y, cov, others, k, m0, V0) for k in kappas]
    lse = lambda v: max(v) + math.log(sum(math.exp(x - max(v)) for x in v)) - math.log(len(v))
    return (lse(ml_rest) - lse(ml_cmd3)) / math.log(10)

def camp_decomposition(mixres, names, key="CMD-3"):
    """Split posterior by whether CMD-3 is sound."""
    i = names.index(key)
    wA = mA = vA = wB = mB = vB = 0.0
    for wi, b, (m, v) in zip(mixres["w"], mixres["subsets"],
                             [(c[1], c[2] ** 2) for c in mixres["components"]]):
        if not b[i]:
            wA += wi; mA += wi * m; vA += wi * (v + m ** 2)
        else:
            wB += wi; mB += wi * m; vB += wi * (v + m ** 2)
    out = {}
    if wA > 0:
        mA /= wA; out["P_cmd3_sound"] = float(wA)
        out["mu_if_cmd3_sound"] = [float(mA), math.sqrt(vA / wA - mA ** 2)]
    if wB > 0:
        mB /= wB; out["P_cmd3_biased"] = float(wB)
        out["mu_if_cmd3_biased"] = [float(mB), math.sqrt(vB / wB - mB ** 2)]
    return out

def delta_from_components(components):
    extra = M.EXP_E ** 2 + M.C0_E ** 2 + (10 * M.OFF_E) ** 2
    comp_d = [(w, M.EXP - M.C0 - 10 * (m + M.OFF), math.sqrt((10 * s) ** 2 + extra))
              for w, m, s in components]
    mean = sum(w * m for w, m, _ in comp_d)
    var = sum(w * (s ** 2 + m ** 2) for w, m, s in comp_d) - mean ** 2
    g = np.linspace(-500, 600, 40001)
    pdf = np.zeros_like(g)
    for w, m, s in comp_d:
        pdf += w * stats.norm.pdf(g, m, s)
    pdf /= np.trapezoid(pdf, g)
    cdf = np.cumsum(pdf); cdf /= cdf[-1]
    qs = {q: float(np.interp(q, cdf, g)) for q in (0.025, 0.16, 0.5, 0.84, 0.975)}
    p_neg = float(np.trapezoid(pdf[g < 0], g[g < 0]))
    return dict(mean=float(mean), sd=math.sqrt(var), quantiles=qs,
                P_delta_negative=p_neg,
                one_sided_z=float(stats.norm.isf(max(p_neg, 1e-300))))

def run():
    R = {}
    y, s = M.F_col("KNTW")
    names = list(M.F_names)
    cov = np.diag(s ** 2)
    i_cmd3 = names.index("CMD-3")

    # ---- headline 1: ee-only, kappa marginalized
    mm = mixture_marg_kappa(y, cov, names)
    R["ee_only"] = dict(mu=[mm["mu_mean"], mm["mu_sd"]], p_sound=mm["p_sound"],
                        camps=camp_decomposition(mm, names),
                        delta=delta_from_components(mm["components"]))
    R["ee_only"]["log10_BF_rest_over_cmd3"] = named_bf(y, cov, names, i_cmd3)

    # ---- headline 2/3: + lattice arbiter
    for tag, lat in (("WP25", M.LAT_FULL_WP25), ("BMWDMZ", M.LAT_BMWDMZ)):
        lp, lpe = M.lattice_implied_pipi(*lat)
        y2 = np.append(y, lp); n2 = len(y2)
        names2 = names + ["LATTICE"]
        cov2 = np.zeros((n2, n2)); cov2[:len(y), :len(y)] = cov; cov2[-1, -1] = lpe ** 2
        mm2 = mixture_marg_kappa(y2, cov2, names2, always_sound=("LATTICE",))
        R[f"ee_lat{tag}"] = dict(mu=[mm2["mu_mean"], mm2["mu_sd"]],
                                 p_sound=mm2["p_sound"],
                                 camps=camp_decomposition(mm2, names2),
                                 delta=delta_from_components(mm2["components"]),
                                 log10_BF_rest_over_cmd3=named_bf(
                                     y2, cov2, names2, i_cmd3))

    # ---- headline 4: grand scenario ee + tau + lattice(BMW/DMZ)
    lp, lpe = M.lattice_implied_pipi(*M.LAT_BMWDMZ)
    y3 = np.append(y, [M.TAU_FULL["value"], lp])
    names3 = names + ["TAU", "LATTICE"]
    n3 = len(y3)
    cov3 = np.zeros((n3, n3)); cov3[:len(y), :len(y)] = cov
    cov3[-2, -2] = M.TAU_FULL["error"] ** 2; cov3[-1, -1] = lpe ** 2
    mm3 = mixture_marg_kappa(y3, cov3, names3, always_sound=("LATTICE",))
    R["grand_ee_tau_latBMWDMZ"] = dict(mu=[mm3["mu_mean"], mm3["mu_sd"]],
                                       p_sound=mm3["p_sound"],
                                       camps=camp_decomposition(mm3, names3),
                                       delta=delta_from_components(mm3["components"]))
    # ultra-agnostic: lattice also gets q=0.5
    mm4 = mixture_marg_kappa(y3, cov3, names3, always_sound=())
    R["grand_all_q"] = dict(mu=[mm4["mu_mean"], mm4["mu_sd"]], p_sound=mm4["p_sound"],
                            delta=delta_from_components(mm4["components"]))

    with open(os.path.join(ROOT, "results", "headline.json"), "w") as f:
        json.dump(R, f, indent=1, default=float)

    for k, v in R.items():
        print("=" * 78); print(k)
        print(f"  mu = {v['mu'][0]:.1f} +- {v['mu'][1]:.1f}")
        print("  P(sound): " + "  ".join(f"{a}={b:.2f}" for a, b in v["p_sound"].items()))
        if "camps" in v:
            print("  camps:", {a: (round(b, 3) if isinstance(b, float) else
                                   [round(x, 2) for x in b]) for a, b in v["camps"].items()})
        d = v["delta"]
        print(f"  Delta a_mu = {d['mean']:.1f} +- {d['sd']:.1f}  "
              f"[2.5%,97.5%] = [{d['quantiles'][0.025]:.0f},{d['quantiles'][0.975]:.0f}]  "
              f"P(<0)={d['P_delta_negative']:.4f}  Z={d['one_sided_z']:.2f}")
        if "log10_BF_rest_over_cmd3" in v:
            print(f"  log10 BF (CMD-3-out vs rest-out) = {v['log10_BF_rest_over_cmd3']:.2f}")

if __name__ == "__main__":
    run()
