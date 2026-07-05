#!/usr/bin/env python3
"""Conflict-aware Bayesian combination of hadronic vacuum polarization inputs to muon g-2.

Layers:
  W : a_mu^{pipi,LO}[0.6,0.88 GeV] per experiment (CMD-3 PRD 109,112002 Table 4)
  F : a_mu^{HVP,LO}[pipi,<=1.8 GeV] per experiment (WP25 Table 5)
  L : lattice (WP25 Sec 3; BMW/DMZ-24)
Models:
  fixed-effects WLS + chi2/Birge; Bayesian additive random effects (grid);
  finite-mixture "sound vs biased" with exact subset enumeration + BMA;
  lattice-as-arbiter variants; propagation to Delta a_mu.
All Gaussian pieces analytic; no MCMC. Units: pipi layers 1e-10, a_mu totals 1e-11.
"""
import json, itertools, math, os
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
INP = json.load(open(os.path.join(ROOT, "data", "inputs.json")))

# ----------------------------------------------------------------------------- core

def wls_fixed(y, cov):
    """Fixed-effects GLS mean with full covariance."""
    y = np.asarray(y, float)
    n = len(y)
    Ci = np.linalg.inv(cov)
    one = np.ones(n)
    var = 1.0 / (one @ Ci @ one)
    mu = var * (one @ Ci @ y)
    chi2 = (y - mu) @ Ci @ (y - mu)
    dof = n - 1
    birge = math.sqrt(chi2 / dof) if dof > 0 else float("nan")
    pval = 1 - stats.chi2.cdf(chi2, dof)
    return dict(mu=mu, se=math.sqrt(var), chi2=chi2, dof=dof, birge=birge,
                p_value=pval, se_scaled=math.sqrt(var) * max(1.0, birge))

def bayes_re(y, cov, tau_scale=10.0, tau_prior="halfnormal",
             mu_lo=None, mu_hi=None, n_mu=1201, n_tau=901, tau_max=None):
    """Additive random-effects: y ~ N(mu*1, cov + tau^2 I); grid posterior."""
    y = np.asarray(y, float)
    n = len(y)
    if mu_lo is None: mu_lo = y.min() - 15
    if mu_hi is None: mu_hi = y.max() + 15
    if tau_max is None: tau_max = 4 * tau_scale
    mus = np.linspace(mu_lo, mu_hi, n_mu)
    taus = np.linspace(0, tau_max, n_tau)
    logp = np.empty((n_tau, n_mu))
    for j, t in enumerate(taus):
        S = cov + (t ** 2) * np.eye(n)
        Ci = np.linalg.inv(S)
        _, logdet = np.linalg.slogdet(S)
        r = y[None, :] - mus[:, None]           # (n_mu, n)
        q = np.einsum("ij,jk,ik->i", r, Ci, r)  # Mahalanobis per mu
        logp[j] = -0.5 * (q + logdet)
    if tau_prior == "halfnormal":
        lp_tau = -0.5 * (taus / tau_scale) ** 2
    elif tau_prior == "halfcauchy":
        lp_tau = -np.log1p((taus / tau_scale) ** 2)
    else:
        raise ValueError(tau_prior)
    logp += lp_tau[:, None]
    logp -= logp.max()
    P = np.exp(logp)
    P /= P.sum()
    p_mu = P.sum(axis=0); p_tau = P.sum(axis=1)
    mu_mean = float((p_mu * mus).sum())
    mu_sd = float(math.sqrt((p_mu * (mus - mu_mean) ** 2).sum()))
    tau_mean = float((p_tau * taus).sum())
    tau_sd = float(math.sqrt((p_tau * (taus - tau_mean) ** 2).sum()))
    cdf = np.cumsum(p_tau)
    tau_q = {q: float(np.interp(q, cdf, taus)) for q in (0.05, 0.5, 0.95)}
    return dict(mu_mean=mu_mean, mu_sd=mu_sd, tau_mean=tau_mean, tau_sd=tau_sd,
                tau_quantiles=tau_q, mus=mus, p_mu=p_mu, taus=taus, p_tau=p_tau)

def mixture_bma(y, cov, names, q_sound=0.5, kappa=15.0, m0=None, V0=200.0 ** 2,
                always_sound=()):
    """Finite mixture: each measurement sound (cov as given) or biased
    (extra kappa^2 variance = marginalized unknown shift N(0,kappa^2)).
    Exact enumeration of 2^n bias assignments; proper prior mu~N(m0,V0).
    Returns subset table, P(sound_i), BMA posterior (Gaussian mixture)."""
    y = np.asarray(y, float)
    n = len(y)
    if m0 is None: m0 = float(np.mean(y))
    one = np.ones(n)
    rows = []
    for mask in itertools.product([0, 1], repeat=n):      # 1 = biased
        b = np.array(mask, bool)
        if any(names[i] in always_sound and b[i] for i in range(n)):
            continue
        S = cov + np.diag(np.where(b, kappa ** 2, 0.0))
        # marginal likelihood: y ~ N(m0*1, S + V0*J)
        M = S + V0 * np.outer(one, one)
        logml = stats.multivariate_normal.logpdf(y, mean=m0 * one, cov=M,
                                                 allow_singular=False)
        k = int(b.sum())
        logprior = k * math.log(1 - q_sound) + (n - k) * math.log(q_sound)
        Ci = np.linalg.inv(S)
        prec = 1.0 / V0 + one @ Ci @ one
        mean = (m0 / V0 + one @ Ci @ y) / prec
        rows.append(dict(biased=b, logw=logml + logprior,
                         mu=mean, var=1.0 / prec))
    logws = np.array([r["logw"] for r in rows])
    w = np.exp(logws - logws.max()); w /= w.sum()
    for r, wi in zip(rows, w): r["w"] = float(wi)
    p_sound = np.zeros(n)
    for r in rows:
        p_sound += r["w"] * (~r["biased"])
    mu_mean = float(sum(r["w"] * r["mu"] for r in rows))
    mu_var = float(sum(r["w"] * (r["var"] + r["mu"] ** 2) for r in rows) - mu_mean ** 2)
    rows.sort(key=lambda r: -r["w"])
    top = [dict(biased=[names[i] for i in range(n) if r["biased"][i]],
                w=round(r["w"], 4), mu=round(r["mu"], 2), sd=round(math.sqrt(r["var"]), 2))
           for r in rows[:8]]
    return dict(p_sound={names[i]: float(p_sound[i]) for i in range(n)},
                mu_mean=mu_mean, mu_sd=math.sqrt(mu_var), top_subsets=top,
                components=[(r["w"], r["mu"], math.sqrt(r["var"])) for r in rows])

def mixture_quantiles(components, qs=(0.025, 0.16, 0.5, 0.84, 0.975), extra_var=0.0,
                      shift=0.0, scale=1.0):
    """Quantiles / tail prob of Gaussian-mixture posterior, optionally transformed
    x -> shift + scale*x and convolved with extra Gaussian variance."""
    lo = min(m - 8 * s for _, m, s in components)
    hi = max(m + 8 * s for _, m, s in components)
    g = np.linspace(lo, hi, 20001)
    pdf = np.zeros_like(g)
    for w, m, s in components:
        pdf += w * stats.norm.pdf(g, m, math.sqrt(s ** 2 + extra_var / scale ** 2))
    pdf /= np.trapezoid(pdf, g)
    cdf = np.cumsum(pdf); cdf /= cdf[-1]
    gg = shift + scale * g
    return {q: float(np.interp(q, cdf, gg)) for q in qs}

# ----------------------------------------------------------------------------- data

W = INP["dataset_W"]["measurements"]
W_names = [m["name"] for m in W]
W_y = np.array([m["value"] for m in W])
W_s = np.array([m["error"] for m in W])

F = INP["dataset_F"]["measurements"]
F_names = [m["name"] for m in F]
F_col = lambda col: (np.array([m[col][0] for m in F]), np.array([m[col][1] for m in F]))
F_cov_frac = np.array([m["coverage"] for m in F])
TAU_FULL = INP["dataset_F"]["tau"]

LAT_FULL_WP25 = INP["lattice"]["full_HVP"]["wp25_average"]          # 713.2(6.1)
LAT_BMWDMZ = next([m["value"], m["error"]]
                  for m in INP["lattice"]["full_HVP"]["individual_totals"]
                  if m["name"] == "BMW/DMZ-24")                     # 715.1(3.4) Nature v2
OFF, OFF_E = INP["translation_1e-10"]["non2pi_offset"]              # 187.3(2.2)
EXP, EXP_E = INP["constants_1e-11"]["a_mu_exp"]
C0, C0_E = INP["constants_1e-11"]["C_non_HVPLO"]

def lattice_implied_pipi(lat, lat_e):
    return lat - OFF, math.hypot(lat_e, OFF_E)

def delta_amu_gauss(pipi, pipi_e):
    """pipi (1e-10) -> Delta a_mu (1e-11): exp - (C + 10*(pipi + OFF))."""
    d = EXP - (C0 + 10 * (pipi + OFF))
    de = math.sqrt(EXP_E ** 2 + C0_E ** 2 + (10 * pipi_e) ** 2 + (10 * OFF_E) ** 2)
    return d, de

def delta_amu_full(full, full_e):
    d = EXP - (C0 + 10 * full)
    de = math.sqrt(EXP_E ** 2 + C0_E ** 2 + (10 * full_e) ** 2)
    return d, de

# ----------------------------------------------------------------------------- runs

def run_layer(tag, y, s, names, cov=None, kappa=15.0, q=0.5, tau_scale=10.0,
              lattice_pipi=None, always_sound=()):
    cov = np.diag(s ** 2) if cov is None else cov
    out = {"names": list(names), "y": list(map(float, y)), "s": list(map(float, s))}
    out["fixed"] = {k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
                    for k, v in wls_fixed(y, cov).items()}
    re = bayes_re(y, cov, tau_scale=tau_scale)
    out["re"] = {k: re[k] for k in ("mu_mean", "mu_sd", "tau_mean", "tau_sd", "tau_quantiles")}
    out["_re_full"] = re
    yy, ss, nn = list(y), list(s), list(names)
    CC = cov
    if lattice_pipi is not None:
        lp, lpe = lattice_pipi
        nn = nn + ["LATTICE"]
        yy = yy + [lp]; ss = ss + [lpe]
        C2 = np.zeros((len(yy), len(yy))); C2[:len(y), :len(y)] = cov
        C2[-1, -1] = lpe ** 2
        CC = C2
        always_sound = tuple(always_sound) + ("LATTICE",)
    mix = mixture_bma(np.array(yy), CC, nn, q_sound=q, kappa=kappa,
                      always_sound=always_sound)
    out["mix"] = {k: mix[k] for k in ("p_sound", "mu_mean", "mu_sd", "top_subsets")}
    out["_mix_full"] = mix
    return out

def main():
    R = {}

    # ---- Layer W: window [0.6,0.88] (independent detectors)
    R["W"] = run_layer("W", W_y, W_s, W_names, kappa=15.0)
    # correlation stress: shared radiative corrections KLOE-BESIII (rho=0.5)
    covw = np.diag(W_s ** 2)
    i_k, i_b = W_names.index("KLOE"), W_names.index("BESIII")
    covw[i_k, i_b] = covw[i_b, i_k] = 0.5 * W_s[i_k] * W_s[i_b]
    R["W_corr_stress"] = run_layer("Wc", W_y, W_s, W_names, cov=covw, kappa=15.0)

    # ---- Layer F: full pipi <=1.8 GeV, three method columns
    for col in ("KNTW", "DHMZ", "CHKLS"):
        y, s = F_col(col)
        R[f"F_{col}"] = run_layer(col, y, s, F_names, kappa=15.0)
    # lattice-as-arbiter (WP25 avg and BMW/DMZ-24), KNTW baseline
    y, s = F_col("KNTW")
    for lat_tag, lat in (("WP25", LAT_FULL_WP25), ("BMWDMZ", LAT_BMWDMZ)):
        lp = lattice_implied_pipi(*lat)
        R[f"F_KNTW_lat{lat_tag}"] = run_layer("Fl", y, s, F_names, kappa=15.0,
                                              lattice_pipi=lp)
        R[f"F_KNTW_lat{lat_tag}"]["lattice_implied_pipi"] = list(lp)
    # completion-correlation stress on F (rows completed by others outside coverage)
    covf = np.outer(s, s) * np.sqrt(np.outer(1 - F_cov_frac, 1 - F_cov_frac))
    np.fill_diagonal(covf, s ** 2)
    R["F_KNTW_corr_stress"] = run_layer("Fc", y, s, F_names, cov=covf, kappa=15.0)

    # ---- sensitivity: kappa, q, tau prior (F/KNTW, headline layer)
    sens = {}
    for kap in (8.0, 15.0, 30.0):
        for qq in (0.3, 0.5, 0.7):
            m = mixture_bma(y, np.diag(s ** 2), F_names, q_sound=qq, kappa=kap)
            sens[f"kappa{kap:g}_q{qq:g}"] = dict(mu=round(m["mu_mean"], 2),
                                                 sd=round(m["mu_sd"], 2),
                                                 p_cmd3=round(m["p_sound"]["CMD-3"], 3),
                                                 p_kloe=round(m["p_sound"]["KLOE"], 3))
    for pr, sc in (("halfnormal", 5.0), ("halfnormal", 10.0), ("halfcauchy", 5.0)):
        b = bayes_re(y, np.diag(s ** 2), tau_scale=sc, tau_prior=pr)
        sens[f"re_{pr}{sc:g}"] = dict(mu=round(b["mu_mean"], 2), sd=round(b["mu_sd"], 2),
                                      tau=round(b["tau_mean"], 2))
    R["sensitivity_F"] = sens

    # ---- leave-one-out on F/KNTW mixture
    loo = {}
    for i, nm in enumerate(F_names):
        idx = [j for j in range(len(F_names)) if j != i]
        m = mixture_bma(y[idx], np.diag(s[idx] ** 2), [F_names[j] for j in idx],
                        q_sound=0.5, kappa=15.0)
        loo[nm] = dict(mu=round(m["mu_mean"], 2), sd=round(m["mu_sd"], 2))
    R["loo_F"] = loo

    # ---- lattice internal consistency
    lw = INP["lattice"]["window_W"]["measurements"]
    post = [m for m in lw if m["name"] != "BMW-20"]     # BMW/DMZ-24 supersedes BMW-20
    lw_y = np.array([m["value"] for m in post]); lw_s = np.array([m["error"] for m in post])
    R["lattice_window"] = dict(
        wp25_avg=INP["lattice"]["window_W"]["wp25_average"],
        post_wp25_fixed={k: float(v) for k, v in
                         wls_fixed(lw_y, np.diag(lw_s ** 2)).items()},
        names=[m["name"] for m in post])
    lf = INP["lattice"]["full_HVP"]["individual_totals"]
    lf_use = [m for m in lf if m["name"] != "BMW-20"]
    lf_y = np.array([m["value"] for m in lf_use]); lf_s = np.array([m["error"] for m in lf_use])
    fx = wls_fixed(lf_y, np.diag(lf_s ** 2))
    reL = bayes_re(lf_y, np.diag(lf_s ** 2), tau_scale=8.0)
    R["lattice_full"] = dict(names=[m["name"] for m in lf_use],
                             fixed={k: float(v) for k, v in fx.items()},
                             re={k: reL[k] for k in ("mu_mean", "mu_sd", "tau_mean",
                                                     "tau_quantiles")})

    # ---- Delta a_mu ladder
    ladder = {}
    ladder["WP25_official_lattice"] = delta_amu_full(*LAT_FULL_WP25)
    ladder["BMWDMZ24_lattice"] = delta_amu_full(*LAT_BMWDMZ)
    for i, nm in enumerate(F_names):
        ladder[f"ee_{nm}_only"] = delta_amu_gauss(y[i], s[i])
    ladder["tau_based"] = delta_amu_gauss(TAU_FULL["value"], TAU_FULL["error"])
    fxF = R["F_KNTW"]["fixed"]
    ladder["ee_naive_fixed"] = delta_amu_gauss(fxF["mu"], fxF["se"])
    ladder["ee_fixed_birge_scaled"] = delta_amu_gauss(fxF["mu"], fxF["se_scaled"])
    ladder["ee_random_effects"] = delta_amu_gauss(R["F_KNTW"]["re"]["mu_mean"],
                                                  R["F_KNTW"]["re"]["mu_sd"])
    # ppi-level lattice-scenario entries double-count the offset error;
    # superseded by the exact full-HVP treatment in revision.py (kept for
    # cross-checking only — do NOT quote).
    ladder["deprecated_v01_ee_mixture_bma"] = delta_amu_gauss(
        R["F_KNTW"]["mix"]["mu_mean"], R["F_KNTW"]["mix"]["mu_sd"])
    ladder["deprecated_v01_ee_plus_latWP25_bma"] = delta_amu_gauss(
        R["F_KNTW_latWP25"]["mix"]["mu_mean"], R["F_KNTW_latWP25"]["mix"]["mu_sd"])
    ladder["deprecated_v01_ee_plus_latBMWDMZ_bma"] = delta_amu_gauss(
        R["F_KNTW_latBMWDMZ"]["mix"]["mu_mean"], R["F_KNTW_latBMWDMZ"]["mix"]["mu_sd"])
    R["ladder"] = {k: dict(delta=round(v[0], 1), err=round(v[1], 1),
                           z=round(v[0] / v[1], 2)) for k, v in ladder.items()}

    # exact mixture-tail significance for headline entries
    extra = EXP_E ** 2 + C0_E ** 2 + (10 * OFF_E) ** 2
    for tag in ("F_KNTW", "F_KNTW_latWP25", "F_KNTW_latBMWDMZ"):
        comp = R[tag]["_mix_full"]["components"]
        qs = mixture_quantiles([(w, EXP - C0 - 10 * (m + OFF), 10 * sd)
                                for w, m, sd in comp],
                               qs=(0.025, 0.16, 0.5, 0.84, 0.975),
                               extra_var=extra, shift=0.0, scale=1.0)
        g = np.linspace(-400, 500, 30001)
        pdf = np.zeros_like(g)
        for w, m, sd in comp:
            mu_d = EXP - C0 - 10 * (m + OFF)
            sd_d = math.sqrt((10 * sd) ** 2 + extra)
            pdf += w * stats.norm.pdf(g, mu_d, sd_d)
        pdf /= np.trapezoid(pdf, g)
        p_neg = float(np.trapezoid(pdf[g < 0], g[g < 0]))
        R[tag]["delta_quantiles"] = {str(k): round(v, 1) for k, v in qs.items()}
        R[tag]["P_delta_negative"] = round(p_neg, 4)
        R[tag]["one_sided_z_from_tail"] = round(stats.norm.isf(p_neg), 2)

    # strip non-serializable
    for k in list(R):
        if isinstance(R[k], dict):
            R[k].pop("_re_full", None); R[k].pop("_mix_full", None)

    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "results.json"), "w") as f:
        json.dump(R, f, indent=1, default=float)

    # ---- console summary
    p = lambda *a: print(*a)
    p("=" * 78)
    p("LAYER W  [0.6,0.88] GeV   (units 1e-10)")
    fw = R["W"]["fixed"]
    p(f"  naive GLS: {fw['mu']:.1f} +- {fw['se']:.1f}   chi2/dof={fw['chi2']:.1f}/{fw['dof']}"
      f"  Birge={fw['birge']:.2f}  p={fw['p_value']:.2e}")
    p(f"  RE: mu={R['W']['re']['mu_mean']:.1f}+-{R['W']['re']['mu_sd']:.1f}"
      f"  tau={R['W']['re']['tau_mean']:.1f}+-{R['W']['re']['tau_sd']:.1f}")
    p(f"  MIX: mu={R['W']['mix']['mu_mean']:.1f}+-{R['W']['mix']['mu_sd']:.1f}")
    p("  P(sound): " + "  ".join(f"{k}={v:.2f}" for k, v in R["W"]["mix"]["p_sound"].items()))
    p("=" * 78)
    p("LAYER F  full pipi<=1.8 GeV (KNTW)")
    ff = R["F_KNTW"]["fixed"]
    p(f"  naive GLS: {ff['mu']:.1f} +- {ff['se']:.1f}   chi2/dof={ff['chi2']:.1f}/{ff['dof']}"
      f"  Birge={ff['birge']:.2f}  p={ff['p_value']:.2e}")
    p(f"  RE: mu={R['F_KNTW']['re']['mu_mean']:.1f}+-{R['F_KNTW']['re']['mu_sd']:.1f}"
      f"  tau={R['F_KNTW']['re']['tau_mean']:.1f}")
    p(f"  MIX: mu={R['F_KNTW']['mix']['mu_mean']:.1f}+-{R['F_KNTW']['mix']['mu_sd']:.1f}")
    p("  P(sound): " + "  ".join(f"{k}={v:.2f}" for k, v in R["F_KNTW"]["mix"]["p_sound"].items()))
    for lt in ("latWP25", "latBMWDMZ"):
        m = R[f"F_KNTW_{lt}"]["mix"]
        p(f"  +{lt}: mu={m['mu_mean']:.1f}+-{m['mu_sd']:.1f}  "
          + "  ".join(f"{k}={v:.2f}" for k, v in m["p_sound"].items() if k != "LATTICE"))
    p("=" * 78)
    p("LATTICE internal: full-HVP set " + str(R["lattice_full"]["names"]))
    lf_ = R["lattice_full"]
    p(f"  naive: {lf_['fixed']['mu']:.1f}+-{lf_['fixed']['se']:.1f} Birge={lf_['fixed']['birge']:.2f}"
      f"  | RE: {lf_['re']['mu_mean']:.1f}+-{lf_['re']['mu_sd']:.1f} tau={lf_['re']['tau_mean']:.1f}")
    p("=" * 78)
    p("DELTA A_MU ladder (1e-11):")
    for k, v in R["ladder"].items():
        p(f"  {k:32s} {v['delta']:8.1f} +- {v['err']:5.1f}   ({v['z']:+.2f} sigma)")
    for tag in ("F_KNTW", "F_KNTW_latWP25", "F_KNTW_latBMWDMZ"):
        p(f"  {tag}: P(Delta<0)={R[tag]['P_delta_negative']:.4f} "
          f" one-sided Z={R[tag]['one_sided_z_from_tail']:.2f}  "
          f"quantiles={R[tag]['delta_quantiles']}")
    p("results/results.json written.")

if __name__ == "__main__":
    main()
