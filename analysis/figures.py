#!/usr/bin/env python3
"""Publication figures (v2, post adversarial review).
Run AFTER meta.py, headline.py, revision.py. Deterministic PDFs via SOURCE_DATE_EPOCH."""
import json, math, os
os.environ.setdefault("SOURCE_DATE_EPOCH", "1751587200")
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
import meta as M
import structures as ST

ROOT = M.ROOT
FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 9.5, "axes.linewidth": 0.8,
                     "xtick.direction": "in", "ytick.direction": "in"})

C_EXP, C_CMD3, C_LAT, C_TAU = "#3b6ea5", "#c0392b", "#1e8449", "#8e6bab"
R = json.load(open(os.path.join(ROOT, "results", "results.json")))
H = json.load(open(os.path.join(ROOT, "results", "headline.json")))
REV = json.load(open(os.path.join(ROOT, "results", "revision.json")))

y_F, s_F = M.F_col("KNTW")
names_F = list(M.F_names)
lat_wp25 = M.lattice_implied_pipi(*M.LAT_FULL_WP25)
lat_bmw = M.lattice_implied_pipi(*M.LAT_BMWDMZ)

# ------------------------------------------------------------------ fig 1 forest
fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.4))
ax = axes[0]
yy = np.arange(len(M.W_names))[::-1]
for i, (nm, v, e) in enumerate(zip(M.W_names, M.W_y, M.W_s)):
    c = C_CMD3 if nm == "CMD-3" else C_EXP
    ax.errorbar(v, yy[i], xerr=e, fmt="o", color=c, ms=4, capsize=2.5, lw=1.3)
fw = R["W"]["fixed"]
ax.axvspan(fw["mu"] - fw["se"], fw["mu"] + fw["se"], color="0.75", alpha=0.55,
           label=f"naive GLS {fw['mu']:.1f}({fw['se']:.1f}), $S_B$={fw['birge']:.2f}")
re = R["W"]["re"]
ax.axvspan(re["mu_mean"] - re["mu_sd"], re["mu_mean"] + re["mu_sd"], color="#e8b84b",
           alpha=0.35, label=f"random effects {re['mu_mean']:.1f}({re['mu_sd']:.1f})")
ax.set_yticks(yy); ax.set_yticklabels(M.W_names)
ax.set_xlabel(r"$a_\mu^{\pi\pi}\,[0.6,0.88\,\mathrm{GeV}]\ \times 10^{10}$")
ax.set_title("(a) window layer — CMD-3 Table 4 integrations", fontsize=9.5)
ax.legend(fontsize=7.5, loc="lower right")

ax = axes[1]
yy = np.arange(len(names_F) + 1)[::-1]
for i, (nm, v, e) in enumerate(zip(names_F, y_F, s_F)):
    c = C_CMD3 if nm == "CMD-3" else C_EXP
    ax.errorbar(v, yy[i], xerr=e, fmt="o", color=c, ms=4, capsize=2.5, lw=1.3)
ax.errorbar(M.TAU_FULL["value"], yy[len(names_F)], xerr=M.TAU_FULL["error"],
            fmt="s", color=C_TAU, ms=4, capsize=2.5, lw=1.3)
labels = names_F + [r"$\tau$ (comb.)"]
for x, e, c, lab in ((lat_wp25[0], lat_wp25[1], C_LAT, "lattice WP25 avg $-$ non-2$\\pi$"),
                     (lat_bmw[0], lat_bmw[1], "#66bb6a",
                      "lattice BMW/DMZ-24 (Nature) $-$ non-2$\\pi$")):
    ax.axvline(x, color=c, lw=1.4, ls="--")
    ax.axvspan(x - e, x + e, color=c, alpha=0.12, label=lab)
mm = H["ee_only"]
ax.axvspan(mm["mu"][0] - mm["mu"][1], mm["mu"][0] + mm["mu"][1], color="0.75",
           alpha=0.55, label=f"mixture BMA, indep. (ee only) {mm['mu'][0]:.1f}({mm['mu'][1]:.1f})")
ax.set_yticks(yy); ax.set_yticklabels(labels)
ax.set_xlabel(r"$a_\mu^{\mathrm{HVP,LO}}[\pi\pi,\leq 1.8\,\mathrm{GeV}]\ \times 10^{10}$")
ax.set_title("(b) full-$\\pi\\pi$ layer (WP25 Table 5, KNTW)", fontsize=9.5)
ax.legend(fontsize=7, loc="lower right")
fig.tight_layout()
fig.savefig(f"{FIG}/fig1_forest.png", dpi=300); fig.savefig(f"{FIG}/fig1_forest.pdf")
plt.close(fig)

# ------------------------------------------------------------------ fig 2 P(sound)
fig, ax = plt.subplots(figsize=(7.6, 3.9))
cases = [("ee_only", "$e^+e^-$ only", "0.45"),
         ("ee_latWP25", "+ lattice (WP25 avg)", C_LAT),
         ("ee_latBMWDMZ", "+ lattice (BMW/DMZ-24)", "#66bb6a")]
x = np.arange(len(names_F)); wbar = 0.26
for k, (key, lab, col) in enumerate(cases):
    ps = REV["scenario_structure_table"][key]["independent"]["p_sound"]
    vals = [ps[nm] for nm in names_F]
    ax.bar(x + (k - 1) * wbar, vals, wbar, label=lab, color=col, edgecolor="k", lw=0.4)
ax.axhline(0.5, color="k", lw=0.7, ls=":")
ax.set_xticks(x); ax.set_xticklabels(names_F)
ax.set_ylabel(r"$P(\mathrm{sound}_i \mid \mathrm{data})$")
ax.set_ylim(0, 1.02)
ax.legend(fontsize=8.5)
ax.set_title("Row-soundness posteriors — independent-bias structure, $\\kappa$ marginalized, $q=1/2$\n"
             "(rows are methodology-completed integrals; BESIII row is 27% other data)",
             fontsize=9)
fig.tight_layout()
fig.savefig(f"{FIG}/fig2_psound.png", dpi=300); fig.savefig(f"{FIG}/fig2_psound.pdf")
plt.close(fig)

# ------------------------------------------------------------------ fig 3 ladder
L = R["ladder"]
T = REV["scenario_structure_table"]
def rev_row(sc, st="independent"):
    o = T[sc][st]
    return (o["delta"][0], o["delta"][1], o["tail_z"])
entries = [
    ("WP25 official (lattice only)", L["WP25_official_lattice"], C_LAT),
    ("lattice BMW/DMZ-24 only (Nature '26)", L["BMWDMZ24_lattice"], C_LAT),
    ("CMD-3 only", L["ee_CMD-3_only"], C_CMD3),
    (r"$\tau$-based (WP25 Eq. 2.22)", L["tau_based"], C_TAU),
    ("BABAR only", L["ee_BABAR_only"], C_EXP),
    ("KLOE only", L["ee_KLOE_only"], C_EXP),
    ("naive $e^+e^-$ average", L["ee_naive_fixed"], "0.35"),
    (r"$e^+e^-$, Birge-scaled", L["ee_fixed_birge_scaled"], "0.35"),
    (r"$e^+e^-$, random effects", L["ee_random_effects"], "0.35"),
    (r"$e^+e^-$, mixture BMA [indep.]", rev_row("ee_only"), "k"),
    (r"$e^+e^-$ + lattice WP25 [indep., exact]", rev_row("ee_latWP25"), "k"),
    (r"$e^+e^-$ + lattice BMW/DMZ [indep., exact]", rev_row("ee_latBMWDMZ"), "k"),
    (r"grand: +$\tau$+lattice [indep., exact]", rev_row("grand_ee_tau_latBMWDMZ"), "k"),
    (r"$e^+e^-$ + BMW/DMZ [coherent bias]", rev_row("ee_latBMWDMZ", "coherent"), "#e67e22"),
    (r"grand, evidence-weighted structure BMA",
     (T["grand_ee_tau_latBMWDMZ"]["structure_bma"]["delta"][0],
      T["grand_ee_tau_latBMWDMZ"]["structure_bma"]["delta"][1],
      T["grand_ee_tau_latBMWDMZ"]["structure_bma"]["tail_z"]),
     "#7d3c98"),
]
fig, ax = plt.subplots(figsize=(7.4, 5.8))
yy = np.arange(len(entries))[::-1]
for (lab, de, col), yi in zip(entries, yy):
    if isinstance(de, dict):
        d, e, z = de["delta"], de["err"], de["delta"] / de["err"]
    else:
        d, e, z = de
    ax.errorbar(d, yi, xerr=e, fmt="o", color=col, ms=4.5, capsize=3, lw=1.5)
    ax.annotate(f"{z:+.1f}$\\sigma$", (d + e + 12, yi), va="center", fontsize=8)
ax.axvline(0, color="k", lw=1)
ax.axvspan(-M.EXP_E, M.EXP_E, color="0.9")
ax.set_yticks(yy); ax.set_yticklabels([e[0] for e in entries], fontsize=8.5)
ax.set_xlabel(r"$\Delta a_\mu = a_\mu^{\rm exp} - a_\mu^{\rm SM}\ \times 10^{11}$")
ax.set_title("Muon $g-2$ anomaly: scenario ladder (tail-based $\\sigma$; exact offset bookkeeping)",
             fontsize=9.5)
ax.set_xlim(-110, 420)
fig.tight_layout()
fig.savefig(f"{FIG}/fig3_ladder.png", dpi=300); fig.savefig(f"{FIG}/fig3_ladder.pdf")
plt.close(fig)

# ------------------------------------------------------------------ fig 4 posteriors (full-HVP level)
fig, axes = plt.subplots(2, 1, figsize=(7.0, 5.6))
gF = np.linspace(682, 730, 2500)
scen_plot = [("ee_only", "$e^+e^-$ only", "0.3", None),
             ("ee_latWP25", "+ lattice WP25", C_LAT, ST.LAT_WP25),
             ("ee_latBMWDMZ", "+ lattice BMW/DMZ-24", "#e67e22", ST.LAT_BMWDMZ)]
mixes = {}
for key, lab, col, lat in scen_plot:
    rows = ST.build_rows(lattice=lat)
    mixes[key] = ST.mixture(rows, structure="independent")
ax = axes[0]
for key, lab, col, lat in scen_plot:
    pdf = np.zeros_like(gF)
    for w, m_, s_ in mixes[key]["components"]:
        if w > 1e-10:
            pdf += w * stats.norm.pdf(gF, m_, s_)
    ax.plot(gF, pdf, color=col, lw=1.8, label=lab)
for i, nm in enumerate(names_F):
    ax.axvline(y_F[i] + ST.OFF, color=C_CMD3 if nm == "CMD-3" else "0.8", lw=0.8,
               ls="-" if nm == "CMD-3" else ":")
ax.axvline(ST.LAT_BMWDMZ[0], color="#66bb6a", lw=1.2, ls="--")
ax.annotate("BMW/DMZ-24", (ST.LAT_BMWDMZ[0] + 0.4, ax.get_ylim()[1] * 0.8),
            fontsize=7.5, color="#2e7d32")
ax.set_xlabel(r"$a_\mu^{\rm HVP,LO}\ \times 10^{10}$")
ax.set_ylabel("posterior density"); ax.legend(fontsize=8.5, loc="upper left")
ax.set_title("(a) BMA posterior of the full HVP contribution (independent-bias structure)",
             fontsize=9.5)
ax = axes[1]
gd = np.linspace(-150, 400, 3000)
extra = ST.EXP_E ** 2 + ST.C0_E ** 2
for key, lab, col, lat in scen_plot:
    pdf = np.zeros_like(gd)
    for w, m_, s_ in mixes[key]["components"]:
        if w > 1e-10:
            mu_d = ST.EXP - ST.C0 - 10 * m_
            sd_d = math.sqrt((10 * s_) ** 2 + extra)
            pdf += w * stats.norm.pdf(gd, mu_d, sd_d)
    ax.plot(gd, pdf, color=col, lw=1.8, label=lab)
    ax.fill_between(gd[gd < 0], 0, pdf[gd < 0], color=col, alpha=0.18)
ax.axvline(0, color="k", lw=1)
ax.axvline(38, color=C_LAT, lw=1, ls="--")
ax.annotate("WP25 official\n(38$\\pm$63)", (44, ax.get_ylim()[1] * 0.72), fontsize=8,
            color=C_LAT)
ax.set_xlabel(r"$\Delta a_\mu \times 10^{11}$")
ax.set_ylabel("posterior density"); ax.legend(fontsize=8.5)
ax.set_title("(b) implied anomaly $\\Delta a_\\mu$ (exact offset bookkeeping)", fontsize=9.5)
fig.tight_layout()
fig.savefig(f"{FIG}/fig4_posteriors.png", dpi=300); fig.savefig(f"{FIG}/fig4_posteriors.pdf")
plt.close(fig)

# ------------------------------------------------------------------ fig 5 bias-structure comparison
fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.8))
struct_cols = {"independent": "0.25", "coherent": "#e67e22", "hierarchical": "#7d3c98"}
for ax, (sc, title, lat) in zip(axes, [("ee_only", "(a) $e^+e^-$ only", None),
                                       ("ee_latBMWDMZ", "(b) + lattice BMW/DMZ-24",
                                        ST.LAT_BMWDMZ)]):
    for st, col in struct_cols.items():
        rows = ST.build_rows(lattice=lat)
        m = ST.mixture(rows, structure=st)
        pdf = np.zeros_like(gd)
        for w, m_, s_ in m["components"]:
            if w > 1e-10:
                mu_d = ST.EXP - ST.C0 - 10 * m_
                sd_d = math.sqrt((10 * s_) ** 2 + extra)
                pdf += w * stats.norm.pdf(gd, mu_d, sd_d)
        o = T[sc][st]
        ax.plot(gd, pdf, color=col, lw=1.8,
                label=f"{st}: {o['delta'][0]:.0f}({o['delta'][1]:.0f}), {o['tail_z']:.1f}$\\sigma$")
    ax.axvline(0, color="k", lw=1)
    ax.set_xlabel(r"$\Delta a_\mu \times 10^{11}$")
    ax.set_title(title, fontsize=9.5)
    ax.legend(fontsize=7.5, title="bias structure", title_fontsize=7.5)
axes[0].set_ylabel("posterior density")
fig.suptitle("The inference is conditional on the bias-correlation structure", fontsize=10, y=1.0)
fig.tight_layout()
fig.savefig(f"{FIG}/fig5_structures.png", dpi=300); fig.savefig(f"{FIG}/fig5_structures.pdf")
plt.close(fig)

# ------------------------------------------------------------------ fig 6 MUonE forecast
MU = REV["muone_forecast"]
fig, ax = plt.subplots(figsize=(7.2, 4.2))
for tag, col, lab in (("independent_0.3pct_stat_curve", "0.25",
                       "independent bias, $\\sigma_{\\rm MUonE}$=0.3%"),
                      ("coherent_0.3pct_stat_curve", "#e67e22",
                       "coherent bias, $\\sigma_{\\rm MUonE}$=0.3%")):
    c = MU[tag]
    ax.plot(c["grid"], c["log10bf"], color=col, lw=1.8, label=lab)
c = MU["independent_0.3pct_stat_curve"]
for camp, col2, lab2 in (("campA", "#2e7d32", "predictive if CMD-3+lattice sound"),
                         ("campB", "#3b6ea5", "predictive if the six sound")):
    fm, fs = MU["independent_0.3pct_stat_curve"][camp]
    pred_sd = math.hypot(fs, MU["independent_0.3pct_stat"]["sigma_muone"])
    g2 = np.linspace(680, 745, 400)
    pdf = stats.norm.pdf(g2, fm, pred_sd)
    ax.fill_between(g2, -5, -5 + pdf / pdf.max() * 1.8, color=col2, alpha=0.25, label=lab2)
ax.axhline(1, color="k", lw=0.8, ls=":"); ax.axhline(-1, color="k", lw=0.8, ls=":")
ax.annotate("$\\geq$10:1 for the six", (681, 1.15), fontsize=8)
ax.annotate("$\\geq$10:1 for CMD-3 camp", (681, -1.6), fontsize=8)
ax.set_xlabel(r"hypothetical MUonE result for $a_\mu^{\rm HVP,LO}\ \times 10^{10}$")
ax.set_ylabel(r"$\log_{10}$ BF (six sound : CMD-3 sound)")
ax.set_title("Pre-posterior forecast: what a MUonE measurement would decide\n"
             "(added to $e^+e^-$ + BMW/DMZ-24; curves = post-MUonE Bayes factor)",
             fontsize=9.5)
ax.legend(fontsize=8, loc="upper right")
ax.set_ylim(-8, 4)
fig.tight_layout()
fig.savefig(f"{FIG}/fig6_muone.png", dpi=300); fig.savefig(f"{FIG}/fig6_muone.pdf")
plt.close(fig)
print("figures written to", FIG)
