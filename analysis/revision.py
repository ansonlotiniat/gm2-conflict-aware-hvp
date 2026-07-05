#!/usr/bin/env python3
"""Revision runs (post adversarial review): bias-structure family, exact offset
bookkeeping, extended sensitivities, q*/crossover, MUonE pre-posterior forecast.
Writes results/revision.json."""
import json, math, os
import numpy as np
from scipy import stats
import structures as S

R = {}
STRUCTS = ("independent", "coherent", "hierarchical")


def summarize(rows, structure, q=0.5, extra_pairs=None):
    m = S.mixture(rows, structure=structure, q=q, extra_pairs=extra_pairs)
    d = S.delta_from_components(m["components"])
    out = dict(F=[round(m["F_mean"], 1), round(m["F_sd"], 1)],
               p_sound={k: round(v, 3) for k, v in m["p_sound"].items()},
               delta=[round(d["mean"], 1), round(d["sd"], 1)],
               tail_z=round(d["tail_z"], 2), P_neg=round(d["P_neg"], 5),
               ci95=[round(d["quantiles"][0.025], 1), round(d["quantiles"][0.975], 1)],
               camps={k: (round(v, 3) if isinstance(v, float) else
                          [round(x, 1) for x in v]) for k, v in S.camps(m).items()})
    return out, m


# ---------------------------------------------------------------- scenario x structure
scenarios = {
    "ee_only": dict(rows=S.build_rows()),
    "ee_latWP25": dict(rows=S.build_rows(lattice=S.LAT_WP25)),
    "ee_latBMWDMZ": dict(rows=S.build_rows(lattice=S.LAT_BMWDMZ)),
    "grand_ee_tau_latBMWDMZ": dict(rows=S.build_rows(tau=True, lattice=S.LAT_BMWDMZ)),
}
table = {}
for sc, cfg in scenarios.items():
    table[sc] = {}
    for st in STRUCTS:
        out, _ = summarize(cfg["rows"], st)
        out["log10_BF_rest_vs_cmd3"] = round(
            S.named_bf_rest_vs_cmd3(cfg["rows"], st), 2)
        table[sc][st] = out
    # (a) equal-weight linear opinion pool over the three structures (a hedge,
    #     NOT Bayesian model averaging), and (b) proper evidence-weighted
    #     structure BMA: equal structure priors x per-structure total evidence.
    mixes = {st: S.mixture(cfg["rows"], structure=st) for st in STRUCTS}
    comps_pool = []
    for st in STRUCTS:
        comps_pool += [(w / len(STRUCTS), mu, sd) for w, mu, sd in mixes[st]["components"]]
    d = S.delta_from_components(comps_pool)
    table[sc]["equal_weight_pool"] = dict(
        delta=[round(d["mean"], 1), round(d["sd"], 1)], tail_z=round(d["tail_z"], 2),
        ci95=[round(d["quantiles"][0.025], 1), round(d["quantiles"][0.975], 1)])
    logZ = {st: mixes[st]["logZ"] for st in STRUCTS}
    zmax = max(logZ.values())
    wst = {st: math.exp(logZ[st] - zmax) for st in STRUCTS}
    tot = sum(wst.values())
    wst = {st: v / tot for st, v in wst.items()}
    comps_bma = []
    for st in STRUCTS:
        comps_bma += [(wst[st] * w, mu, sd) for w, mu, sd in mixes[st]["components"]]
    d = S.delta_from_components(comps_bma)
    table[sc]["structure_bma"] = dict(
        delta=[round(d["mean"], 1), round(d["sd"], 1)], tail_z=round(d["tail_z"], 2),
        ci95=[round(d["quantiles"][0.025], 1), round(d["quantiles"][0.975], 1)],
        structure_weights={st: round(v, 3) for st, v in wst.items()},
        log10_evidence_coh_over_ind=round((logZ["coherent"] - logZ["independent"])
                                          / math.log(10), 2))
R["scenario_structure_table"] = table

# ---------------------------------------------------------------- joint flip grid (structure x column x offset)
flip_grid = {}
for st in ("independent", "coherent"):
    for col in ("KNTW", "DHMZ", "CHKLS"):
        for sh in (-2.2, 0.0, 2.2):
            r = S.build_rows(column=col, lattice=S.LAT_BMWDMZ, off_shift=sh)
            flip_grid[f"{st}_{col}_off{sh:+g}"] = round(
                S.named_bf_rest_vs_cmd3(r, st), 2)
R["flip_grid"] = flip_grid

# ---------------------------------------------------------------- sensitivities (flip scenario, independent)
rows_flip = S.build_rows(lattice=S.LAT_BMWDMZ)
sens = {}

# q sweep + analytic crossover q* (posterior named odds = BF * (q/(1-q))^5)
bf = S.named_bf_rest_vs_cmd3(rows_flip, "independent")
qs = {}
for q in (0.5, 0.6, 0.65, 0.7, 0.8):
    m = S.mixture(rows_flip, structure="independent", q=q)
    post_odds = bf + 5 * math.log10(q / (1 - q))
    qs[f"q{q:g}"] = dict(P_cmd3_sound=round(m["p_sound"]["CMD-3"], 3),
                         log10_post_odds_rest_vs_cmd3=round(post_odds, 2))
x = 10 ** (-bf / 5)          # q/(1-q) at crossover
sens["q_sweep"] = qs
sens["q_star"] = round(x / (1 + x), 3)
sens["log10_BF_flip"] = round(bf, 2)

# CMD-3 error inflation (ee-only exclusion odds + flip scenario)
infl = {}
for f in (1.0, 1.25, 1.5, 2.0):
    r_ee = S.build_rows(cmd3_scale=f)
    infl[f"x{f:g}"] = dict(
        ee_only_log10BF=round(S.named_bf_rest_vs_cmd3(r_ee, "independent"), 2),
        flip_log10BF=round(S.named_bf_rest_vs_cmd3(
            S.build_rows(lattice=S.LAT_BMWDMZ, cmd3_scale=f), "independent"), 2))
sens["cmd3_error_inflation"] = infl

# offset +-1 sigma (Belle-II 3pi direction is +): shifts ee/tau rows vs lattice
offs = {}
for sh in (-2.2, 0.0, 2.2):
    r = S.build_rows(lattice=S.LAT_BMWDMZ, off_shift=sh)
    offs[f"off{sh:+g}"] = round(S.named_bf_rest_vs_cmd3(r, "independent"), 2)
sens["offset_shift_flipBF"] = offs

# methodology columns for the flip
cols = {}
for col in ("KNTW", "DHMZ", "CHKLS"):
    r = S.build_rows(column=col, lattice=S.LAT_BMWDMZ)
    out, _ = summarize(r, "independent")
    cols[col] = dict(log10BF=round(S.named_bf_rest_vs_cmd3(r, "independent"), 2),
                     delta=out["delta"], tail_z=out["tail_z"])
sens["columns_flip"] = cols

# facility-correlation stress (Novosibirsk pairs; dataset F uses SND20 naming)
fac = {}
for rho in (0.0, 0.3, 0.5):
    ep = [("SND20", "CMD-3", rho), ("CMD-2", "SND06", rho)] if rho else None
    r = S.build_rows()
    fac[f"rho{rho:g}"] = round(S.named_bf_rest_vs_cmd3(r, "independent",
                                                       extra_pairs=ep), 2)
sens["facility_rho_eeBF"] = fac

# tau-ee correlation stress for the grand scenario
r_g = S.build_rows(tau=True, lattice=S.LAT_BMWDMZ)
ee_names = [m["name"] for m in S.F_ROWS if m["name"] != "CMD-3"]
ep_tau = [("TAU", nm, 0.3) for nm in ee_names]
out_tau, _ = summarize(r_g, "independent", extra_pairs=ep_tau)
sens["grand_tau_rho0.3"] = dict(delta=out_tau["delta"], tail_z=out_tau["tail_z"])
R["sensitivities"] = sens

# ---------------------------------------------------------------- MUonE pre-posterior forecast
def camp_predictive(rows, biased_names, structure):
    """Conditional posterior of F under a named assignment (kappa-marginalized)."""
    y = np.array([r["full"] for r in rows]); names = [r["name"] for r in rows]
    C = S.base_cov(rows); m0 = float(np.mean(y))
    b = np.array([1.0 if r["name"] in biased_names else 0.0 for r in rows])
    ws, ms, vs = [], [], []
    for kap in S.KAPPAS:
        Sm = C + S.bias_cov(b, kap, structure)
        logml, mean, var = S._logml_and_post(y, Sm, m0, 200.0 ** 2)
        ws.append(logml); ms.append(mean); vs.append(var)
    ws = np.exp(np.array(ws) - max(ws)); ws /= ws.sum()
    mean = float(np.sum(ws * np.array(ms)))
    var = float(np.sum(ws * (np.array(vs) + np.array(ms) ** 2)) - mean ** 2)
    return mean, math.sqrt(var)

muone = {}
others = [m["name"] for m in S.F_ROWS if m["name"] != "CMD-3"]
for st in ("independent", "coherent"):
    campA = camp_predictive(rows_flip, others, st)      # CMD-3+lattice sound
    campB = camp_predictive(rows_flip, ["CMD-3"], st)   # six sound
    for tag, sM in (("0.3pct_stat", 0.003 * 713.2), ("0.5pct", 0.005 * 713.2)):
        grid = np.linspace(680, 745, 66)
        bf_curve = []
        for mval in grid:
            r2 = S.build_rows(lattice=S.LAT_BMWDMZ, muone=(float(mval), sM))
            bf_curve.append(S.named_bf_rest_vs_cmd3(r2, st))
        bf_curve = np.array(bf_curve)
        res = {}
        for camp, (fm, fs) in (("A_cmd3lat", campA), ("B_six", campB)):
            pred_sd = math.hypot(fs, sM)
            pdf = stats.norm.pdf(grid, fm, pred_sd)
            pdf /= pdf.sum()
            p_dec_A = float(pdf[bf_curve <= -1].sum())   # >=10:1 for CMD-3 camp
            p_dec_B = float(pdf[bf_curve >= 1].sum())    # >=10:1 for six camp
            res[camp] = dict(pred=[round(fm, 1), round(pred_sd, 1)],
                             P_decisive_for_cmd3camp=round(p_dec_A, 3),
                             P_decisive_for_sixcamp=round(p_dec_B, 3))
        muone[f"{st}_{tag}"] = dict(sigma_muone=round(sM, 2), camps=res,
                                    bf_at_713=round(float(np.interp(713.2, grid, bf_curve)), 2),
                                    bf_at_696=round(float(np.interp(696.0, grid, bf_curve)), 2))
        muone[f"{st}_{tag}_curve"] = dict(grid=[float(g) for g in grid],
                                          log10bf=[round(float(v), 3) for v in bf_curve],
                                          campA=[round(campA[0], 1), round(campA[1], 1)],
                                          campB=[round(campB[0], 1), round(campB[1], 1)])
# pure-arbiter variant: MUonE as the sole external witness (no lattice row)
rows_ee = S.build_rows()
for st in ("independent",):
    campA = camp_predictive(rows_ee, others, st)        # only CMD-3 sound
    campB = camp_predictive(rows_ee, ["CMD-3"], st)     # six sound
    for tag, sM in (("0.3pct_stat", 0.003 * 713.2), ("0.5pct", 0.005 * 713.2)):
        grid = np.linspace(680, 745, 66)
        bf_curve = np.array([S.named_bf_rest_vs_cmd3(
            S.build_rows(muone=(float(mv), sM)), st) for mv in grid])
        res = {}
        for camp, (fm, fs) in (("A_cmd3", campA), ("B_six", campB)):
            pred_sd = math.hypot(fs, sM)
            pdf = stats.norm.pdf(grid, fm, pred_sd); pdf /= pdf.sum()
            res[camp] = dict(pred=[round(fm, 1), round(pred_sd, 1)],
                             P_decisive_for_cmd3camp=round(float(pdf[bf_curve <= -1].sum()), 3),
                             P_decisive_for_sixcamp=round(float(pdf[bf_curve >= 1].sum()), 3))
        muone[f"pure_{st}_{tag}"] = dict(sigma_muone=round(sM, 2), camps=res)
        muone[f"pure_{st}_{tag}_curve"] = dict(grid=[float(g) for g in grid],
                                               log10bf=[round(float(v), 3) for v in bf_curve],
                                               campA=[round(campA[0], 1), round(campA[1], 1)],
                                               campB=[round(campB[0], 1), round(campB[1], 1)])
R["muone_forecast"] = muone

os.makedirs(os.path.join(S.ROOT, "results"), exist_ok=True)
with open(os.path.join(S.ROOT, "results", "revision.json"), "w") as f:
    json.dump(R, f, indent=1, default=float)

# ---------------------------------------------------------------- console
print("=" * 100)
print("SCENARIO x STRUCTURE (Delta a_mu 1e-11, tail Z, CI95, BF, P_sound[CMD-3])")
for sc, sd in table.items():
    print(f"--- {sc}")
    for st, o in sd.items():
        if st in ("equal_weight_pool", "structure_bma"):
            print(f"  {st:18s} D={o['delta'][0]:6.1f}({o['delta'][1]:.1f}) Z={o['tail_z']:5.2f} CI{o['ci95']}"
                  + (f" w={o['structure_weights']}" if "structure_weights" in o else ""))
        else:
            print(f"  {st:13s} D={o['delta'][0]:6.1f}({o['delta'][1]:.1f}) Z={o['tail_z']:5.2f} "
                  f"CI{o['ci95']} BF={o['log10_BF_rest_vs_cmd3']:+5.2f} "
                  f"P(CMD3)={o['p_sound'].get('CMD-3', float('nan')):.3f} camps={o['camps']}")
print("=" * 100)
print("SENSITIVITIES:", json.dumps(sens, indent=1))
print("=" * 100)
print("MUONE:", json.dumps({k: v for k, v in muone.items() if not k.endswith('_curve')}, indent=1))

# ---------------------------------------------------------------- extra checks (self-contained versions of review-run checks)
rng = np.random.default_rng(20260704)
y7, s7 = np.array([m["KNTW"][0] for m in S.F_ROWS]), np.array([m["KNTW"][1] for m in S.F_ROWS])
extra_checks = {}

# PPC on range statistic (fixed effects vs independent-mixture BMA)
mu_fe = float(np.sum(y7 / s7**2) / np.sum(1 / s7**2))
obs_range = float(y7.max() - y7.min())
sims = rng.normal(mu_fe, s7, size=(100000, 7))
p_fe = float(np.mean(sims.max(1) - sims.min(1) >= obs_range))
m_ee = S.mixture(S.build_rows(), structure="independent")
w = np.array([c[0] for c in m_ee["components"]])
idx = rng.choice(len(w), size=20000, p=w / w.sum())
kap_seq = np.tile(np.repeat(S.KAPPAS, 1), len(m_ee["subsets"]) // len(S.KAPPAS))
ranges = np.empty(len(idx))
for t, j in enumerate(idx):
    mu_j = rng.normal(m_ee["components"][j][1], m_ee["components"][j][2])
    b = m_ee["subsets"][j][:7]
    sig = np.sqrt(s7**2 + np.where(b, kap_seq[j]**2, 0.0))
    yy = rng.normal(mu_j, sig)
    ranges[t] = yy.max() - yy.min()
p_mix = float(np.mean(ranges >= obs_range))
extra_checks["ppc_range"] = dict(observed=round(obs_range, 1),
                                 p_fixed_effects=round(p_fe, 4), p_mixture=round(p_mix, 3))

# Student-t(4) random effects (grid)
mus = np.linspace(480, 545, 651); taus = np.linspace(0, 40, 401)
logp = np.full((len(taus), len(mus)), -np.inf)
for j, t in enumerate(taus):
    sc = np.sqrt(s7**2 + t**2)
    ll = stats.t.logpdf((y7[None, :] - mus[:, None]) / sc, df=4).sum(1) - np.log(sc).sum()
    logp[j] = ll - 0.5 * (t / 10.0) ** 2
P = np.exp(logp - logp.max()); P /= P.sum()
pmu = P.sum(0)
mu_t = float((pmu * mus).sum()); sd_t = float(np.sqrt((pmu * (mus - mu_t) ** 2).sum()))
extra_checks["student_t4_re"] = dict(mu=round(mu_t, 1), sd=round(sd_t, 1))

# leave-two-out worst pair (independent mixture, ee-only)
import itertools as it
worst = None
base_mu = m_ee["F_mean"]
for i, j in it.combinations(range(7), 2):
    keep = [k for k in range(7) if k not in (i, j)]
    rows = [dict(name=S.F_ROWS[k]["name"], full=y7[k] + S.OFF, sigma=s7[k],
                 off=True, doubt=True) for k in keep]
    mm = S.mixture(rows, structure="independent")
    d = S.delta_from_components(mm["components"])
    shift = abs(mm["F_mean"] - base_mu)
    if worst is None or shift > worst[2]:
        worst = (S.F_ROWS[i]["name"], S.F_ROWS[j]["name"], shift,
                 round(d["mean"], 1), round(d["sd"], 1), round(d["tail_z"], 2))
extra_checks["leave_two_out_worst"] = dict(pair=[worst[0], worst[1]],
                                           F_shift=round(worst[2], 1),
                                           delta=[worst[3], worst[4]], tail_z=worst[5])
R["extra_checks"] = extra_checks
with open(os.path.join(S.ROOT, "results", "revision.json"), "w") as f:
    json.dump(R, f, indent=1, default=float)
print("EXTRA:", json.dumps(extra_checks, indent=1))
