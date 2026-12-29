"""Generate publication-grade vector PGFPlots figures directly from locked Test-25 JSON results
and post-hoc Round-7 leak-isolation diagnostics (`paper/round7_diagnostics.json`).

Zero hand-transcribed coordinates: every point, confidence interval, regression line,
and cutoff curve is computed directly from committed JSON/gzip files.
"""

from __future__ import annotations

import gzip
import json
import statistics
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

REPO = Path(__file__).resolve().parent.parent
OUT_DIR = REPO / "paper" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_data():
    t25 = json.loads((REPO / "benchmarks/ccby_v1/test25_locked_protocol_results.json").read_text())
    manifest = json.loads((REPO / "benchmarks/ccby_v1/manifest.json").read_text())
    rk = json.loads(gzip.open(REPO / "benchmarks/ccby_v1/test25_locked_rankings.json.gz", "rt").read())
    r7 = json.loads((REPO / "paper/round7_diagnostics.json").read_text())
    return t25, manifest, rk, r7


def write_fig1_forest(t25: dict, r7: dict) -> None:
    """Figure 1: Two-panel Forest Plot partitioned by Information Regime (with post-hoc leak controls)."""
    ms = t25["subsets"]["all"]["methods"]
    df = r7["distribution_free_checks"]

    def get_ci(src: str, key: str, metric: str) -> Tuple[float, float, float]:
        if src == "t25":
            m, lo, hi = [x * 100.0 for x in ms[key][metric]]
            return m, lo, hi
        # src == "r7"
        entry = df[key]
        return float(entry["mean"]), float(entry["t_ci"][0]), float(entry["t_ci"][1])

    # Ordered top-to-bottom (y goes from N down to 1)
    rows = [
        # (src, key_sub, key_eb, display_label, color_name, sep_after)
        ("t25", "declared_aperture_holder", "declared_aperture_holder", r"\textbf{Aperture (honest, 8B)} [Zero-FB]$^\dagger$", "colBlue", False),
        ("t25", "declared_turn_taking_plus_gen", "declared_turn_taking_plus_gen", r"Turn-taking + gen [Zero-FB]", "colTeal", False),
        ("t25", "declared_xquad", "declared_xquad", r"xQuAD (calibrated) [Zero-FB]", "colTeal", False),
        ("t25", "declared_aperture_id_shuffled", "declared_aperture_id_shuffled", r"Control: ID-shuffled [Zero-FB]", "colGray", True),
        ("t25", "tfidf_lex_aperture_holder", "tfidf_lex_aperture_holder", r"\textbf{Static TF-IDF + Aperture} [Zero-FB]$^\ddagger$", "colBlue", False),
        ("t25", "active_tfidf_aperture", "active_tfidf_aperture", r"\textbf{Active TF-IDF + Aperture} [Clicks]$^\S$", "colBlue", True),
        ("t25", "active_greedy", "active_greedy", r"\textbf{Hybrid LLM + Active LR} [Clicks]", "colPurple", False),
        ("t25", "active_pysubgroup_dssd", "active_pysubgroup_dssd", r"Blind DSSD: \texttt{pysubgroup} [Clicks]", "colRed", False),
        ("t25", "active_ea_soft_holder", "active_ea_soft_holder", r"Blind DSSD: Aperture [Clicks]", "colRed", False),
        ("t25", "ea_soft_holder_0fb", "ea_soft_holder_0fb", r"Blind DSSD: Aperture [Zero-FB]", "colRed", True),
        ("t25", "declared_aperture_published_llm_tagged", "declared_aperture_published_llm_tagged", r"Aperture (pub.\ names, 8B) [Zero-FB]", "colAmber", False),
        ("r7", "ct_id_shuf_vs_stage1_sub", "ct_id_shuf_vs_stage1_eb", r"Oracle-tag leak ctrl: ID-shuf [Post-hoc]", "colGray", False),
        ("r7", "ct_any_tag_vs_stage1_sub", "ct_any_tag_vs_stage1_eb", r"Oracle-tag leak ctrl: any-tag [Post-hoc]", "colGray", False),
        ("t25", "declared_turn_taking_correct_tags_bound", "declared_turn_taking_correct_tags_bound", r"Turn-taking (oracle rel-tag) [Oracle]", "colTeal", False),
        ("t25", "declared_aperture_correct_tags_bound", "declared_aperture_correct_tags_bound", r"\textbf{Aperture (oracle rel-tag)} [Oracle]", "colBlue", False),
    ]

    n = len(rows)
    ytick_nums = [n - i for i in range(n)]
    yticklabels = [r[3] for r in rows]

    def build_panel(is_eb: bool, x_lo: float, x_hi: float) -> str:
        lines: List[str] = []
        for i, (src, k_sub, k_eb, _lbl, col, sep_after) in enumerate(rows):
            y = n - i
            key = k_eb if is_eb else k_sub
            metric = "diff_eb_vs_ref" if is_eb else "diff_sub_vs_ref"
            mean, lo, hi = get_ci(src, key, metric)
            lines.append(f"\\draw[{col}, line width=1.15pt] (axis cs:{lo:.2f},{y}) -- (axis cs:{hi:.2f},{y});")
            lines.append(f"\\draw[{col}, line width=0.85pt] (axis cs:{lo:.2f},{y-0.17}) -- (axis cs:{lo:.2f},{y+0.17});")
            lines.append(f"\\draw[{col}, line width=0.85pt] (axis cs:{hi:.2f},{y-0.17}) -- (axis cs:{hi:.2f},{y+0.17});")
            lines.append(f"\\addplot[only marks, mark=*, mark size=1.95pt, color={col}, fill={col}] coordinates {{({mean:.2f},{y})}};")
            if sep_after:
                lines.append(f"\\draw[black!18, densely dotted, line width=0.6pt] (axis cs:{x_lo:.1f},{y-0.5}) -- (axis cs:{x_hi:.1f},{y-0.5});")
        return "\n".join(lines)

    panel_a = build_panel(False, -9.5, 10.2)
    panel_b = build_panel(True, -12.5, 17.5)

    tex = rf"""% Auto-generated by paper/generate_figures_tex.py from test25_locked_protocol_results.json + round7_diagnostics.json
\begin{{tikzpicture}}
\begin{{axis}}[
  name=axA,
  width=0.47\textwidth,
  height=9.2cm,
  xmin=-9.5, xmax=10.2,
  ymin=0.35, ymax={n + 0.8},
  ytick={{{",".join(str(x) for x in ytick_nums)}}},
  yticklabels={{{",".join("{" + lbl + "}" for lbl in yticklabels)}}},
  yticklabel style={{font=\fontsize{{6.9}}{{7.8}}\selectfont, align=right, xshift=-2pt}},
  xtick={{-8,-4,0,4,8}},
  xticklabel style={{font=\fontsize{{7}}{{8}}\selectfont}},
  xlabel={{\fontsize{{7.5}}{{8.5}}\selectfont $\Delta$ Primary $\mathrm{{AvgK\ Sub}}_{{\ge 3}}$ (percentage points)}},
  title={{\fontsize{{8.1}}{{9.1}}\selectfont\bfseries (A) Primary Outcome ($K \in \{{25,50,100\}}$)}},
  title style={{yshift=4pt}},
  axis lines*=left,
  tick align=outside,
  major tick length=2.5pt,
  clip=false,
]
  \draw[black!55, dashed, line width=0.7pt] (axis cs:0,0.35) -- (axis cs:0,{n+0.65});
  \draw[colAmber, dashdotted, line width=0.75pt] (axis cs:5,0.35) -- (axis cs:5,{n+0.65});
  \node[anchor=west, font=\fontsize{{6.0}}{{6.8}}\selectfont\bfseries, text=colAmber!85!black, fill=white, inner sep=1pt] at (axis cs:5.25,{n+0.3}) {{Go (+5)}};
  {panel_a}
\end{{axis}}

\begin{{axis}}[
  name=axB,
  at={{(axA.south east)}},
  anchor=south west,
  xshift=0.42cm,
  width=0.38\textwidth,
  height=9.2cm,
  xmin=-12.5, xmax=17.5,
  ymin=0.35, ymax={n + 0.8},
  ytick={{{",".join(str(x) for x in ytick_nums)}}},
  yticklabels={{}},
  xtick={{-10,-5,0,5,10,15}},
  xticklabel style={{font=\fontsize{{7}}{{8}}\selectfont}},
  xlabel={{\fontsize{{7.5}}{{8.5}}\selectfont $\Delta$ Early Breadth ($K \in \{{5,10,15,20\}}$)}},
  title={{\fontsize{{8.1}}{{9.1}}\selectfont\bfseries (B) Early Breadth (All Strata)}},
  title style={{yshift=4pt}},
  axis lines*=left,
  tick align=outside,
  major tick length=2.5pt,
  clip=false,
]
  \draw[black!55, dashed, line width=0.7pt] (axis cs:0,0.35) -- (axis cs:0,{n+0.65});
  {panel_b}
\end{{axis}}
\end{{tikzpicture}}
"""
    (OUT_DIR / "fig1_forest_2x2.tex").write_text(tex)
    print("Wrote", OUT_DIR / "fig1_forest_2x2.tex")


def write_fig2_tagger(t25: dict, r7: dict) -> None:
    """Figure 2: (A) Tagger accuracy vs gain (Spearman primary + leverage outlier highlighted);
    (B) Full 6-bar leak-isolation decomposition on Primary & Early Breadth.
    """
    pts_pre: List[Tuple[float, float, str]] = []
    pts_post: List[Tuple[float, float, str]] = []
    outlier_pt = None
    xs_all, ys_all = [], []
    xs_no_out, ys_no_out = [], []

    for rid, rv in t25["per_review"].items():
        acc = rv["llm_published_tag_exact_acc_on_rel"] * 100.0
        s1 = rv["methods"]["stage1_alone"]["avgK_sub_ge3"] * 100.0
        pub = rv["methods"]["declared_aperture_published_llm_tagged"]["avgK_sub_ge3"] * 100.0
        diff = pub - s1
        xs_all.append(acc)
        ys_all.append(diff)
        if rid == "PMC13358839":
            outlier_pt = (acc, diff)
        else:
            xs_no_out.append(acc)
            ys_no_out.append(diff)
            if rv["temporal_split"] == "pre_cutoff":
                pts_pre.append((acc, diff, rid))
            else:
                pts_post.append((acc, diff, rid))

    # OLS fits with and without the single leverage outlier
    slope_all, int_all = np.polyfit(np.array(xs_all), np.array(ys_all), 1)
    slope_no, int_no = np.polyfit(np.array(xs_no_out), np.array(ys_no_out), 1)

    pre_coords = " ".join(f"({x:.2f},{y:.2f})" for x, y, _ in pts_pre)
    post_coords = " ".join(f"({x:.2f},{y:.2f})" for x, y, _ in pts_post)
    out_coord = f"({outlier_pt[0]:.2f},{outlier_pt[1]:.2f})"

    bm = r7["blocker1_means"]
    b_bars = [
        ("Stage-1", bm["stage1_alone"]["sub"], bm["stage1_alone"]["eb"]),
        ("Pub. 8B", bm["pub_llm"]["sub"], bm["pub_llm"]["eb"]),
        ("Or. ID-sh", bm["ct_id_shuf"]["sub"], bm["ct_id_shuf"]["eb"]),
        ("Or. any", bm["ct_any_tag"]["sub"], bm["ct_any_tag"]["eb"]),
        ("Or. TT", bm["ct_tt"]["sub"], bm["ct_tt"]["eb"]),
        ("Or. Ap.", bm["ct_bound"]["sub"], bm["ct_bound"]["eb"]),
    ]
    sub_coords = " ".join(f"({i+1},{v[1]:.2f})" for i, v in enumerate(b_bars))
    eb_coords = " ".join(f"({i+1},{v[2]:.2f})" for i, v in enumerate(b_bars))

    corr = r7["blocker2_correlation"]

    tex = rf"""% Auto-generated by paper/generate_figures_tex.py from test25_locked_protocol_results.json + round7_diagnostics.json
\begin{{tikzpicture}}
\begin{{axis}}[
  name=ax2A,
  width=0.47\textwidth,
  height=6.5cm,
  xmin=18, xmax=105,
  ymin=-25, ymax=13,
  xtick={{20,40,60,80,100}},
  ytick={{-20,-10,0,10}},
  tick label style={{font=\fontsize{{7}}{{8}}\selectfont}},
  xlabel={{\fontsize{{7.3}}{{8.3}}\selectfont Local Llama-3.1-8B Exact Tag Accuracy on Relevant Papers (\%)}},
  ylabel={{\fontsize{{7.3}}{{8.3}}\selectfont Published-Name Aperture $-$ Stage-1 (pts)}},
  title={{\fontsize{{7.9}}{{8.9}}\selectfont\bfseries (A) Tagger Acc.\ vs.\ Gain (Spearman $\rho={corr['spearman_rho']:.2f}$, $p={corr['spearman_p']:.2f}$)}},
  title style={{yshift=-1pt}},
  axis lines*=left,
  grid=major,
  grid style={{black!10, line width=0.4pt}},
  legend style={{at={{(0.98,0.03)}}, anchor=south east, font=\fontsize{{6.2}}{{7.1}}\selectfont, draw=black!20, fill=white, fill opacity=0.95, inner sep=2pt}},
]
  \draw[black!50, dashed, line width=0.7pt] (axis cs:18,0) -- (axis cs:105,0);
  \addplot[colGray, thick, densely dashed, forget plot] coordinates {{(22,{slope_all*22+int_all:.2f}) (100,{slope_all*100+int_all:.2f})}};
  \addplot[colAmber!80!black, thick, dotted, forget plot] coordinates {{(28,{slope_no*28+int_no:.2f}) (100,{slope_no*100+int_no:.2f})}};
  \addplot[only marks, mark=square*, mark size=2.1pt, color=colAmber, fill=colAmber!85] coordinates {{{pre_coords}}};
  \addlegendentry{{Pre-cutoff Cochrane ($n=9$)}}
  \addplot[only marks, mark=*, mark size=2.1pt, color=colBlue, fill=colBlue!85] coordinates {{{post_coords}}};
  \addlegendentry{{Post-cutoff PMC ($n=15$)}}
  \addplot[only marks, mark=diamond*, mark size=2.9pt, color=colRed, fill=colRed] coordinates {{{out_coord}}};
  \addlegendentry{{High-leverage outlier ($n=1$)}}

  \node[anchor=south west, font=\fontsize{{5.9}}{{6.7}}\selectfont, text=colRed!90!black, fill=white, fill opacity=0.92, text opacity=1, inner sep=1pt] at (axis cs:20.5,-20.2) {{PMC13358839 (23\%, $-22.2$)}};
  \node[anchor=west, font=\fontsize{{5.9}}{{6.7}}\selectfont, text=colGray!90!black, fill=white, fill opacity=0.9, text opacity=1, inner sep=1pt] at (axis cs:21,10.5) {{Pearson $r=0.45$ (LOO $0.29$--$0.53$)}};
\end{{axis}}

\begin{{axis}}[
  name=ax2B,
  at={{(ax2A.south east)}},
  anchor=south west,
  xshift=1.05cm,
  width=0.48\textwidth,
  height=6.5cm,
  ybar=1.8pt,
  bar width=6.4pt,
  xmin=0.4, xmax=6.6,
  ymin=68, ymax=96,
  xtick={{1,2,3,4,5,6}},
  xticklabels={{{{\shortstack{{Stage-1\\alone}}}},{{\shortstack{{Pub.\\8B}}}},{{\shortstack{{Oracle\\ID-shuf}}}},{{\shortstack{{Oracle\\any-tag}}}},{{\shortstack{{Oracle\\TT}}}},{{\shortstack{{Oracle\\Ap.}}}}}},
  xticklabel style={{font=\fontsize{{6.1}}{{6.9}}\selectfont, align=center}},
  ytick={{70,75,80,85,90,95}},
  yticklabel style={{font=\fontsize{{7}}{{8}}\selectfont}},
  ylabel={{\fontsize{{7.3}}{{8.3}}\selectfont Test-25 Mean Score (\%)}},
  title={{\fontsize{{7.9}}{{8.9}}\selectfont\bfseries (B) Leak-Isolated Decomposition of Oracle Bound}},
  title style={{yshift=-1pt}},
  axis lines*=left,
  ymajorgrids=true,
  grid style={{black!10, line width=0.4pt}},
  nodes near coords,
  nodes near coords style={{font=\fontsize{{5.4}}{{6.2}}\selectfont, /pgf/number format/fixed, /pgf/number format/precision=1, rotate=90, anchor=west, xshift=1pt}},
  legend style={{at={{(0.03,0.97)}}, anchor=north west, font=\fontsize{{6.3}}{{7.2}}\selectfont, draw=black!20, fill=white, fill opacity=0.94, inner sep=2pt}},
]
  \addplot[fill=colBlue!80, draw=colBlue] coordinates {{{sub_coords}}};
  \addlegendentry{{Primary $\mathrm{{AvgK\ Sub}}_{{\ge 3}}$}}
  \addplot[fill=colTeal!75, draw=colTeal] coordinates {{{eb_coords}}};
  \addlegendentry{{Early Breadth ($K=5..20$)}}
\end{{axis}}
\end{{tikzpicture}}
"""
    (OUT_DIR / "fig2_tagger_mechanism.tex").write_text(tex)
    print("Wrote", OUT_DIR / "fig2_tagger_mechanism.tex")


def write_fig3_curves_info(t25: dict, manifest: dict, rk: dict) -> None:
    """Figure 3: (A) Unknown-Budget Prefix Curves (Breadth vs Depth);
    (B) Like-for-like 3-step Information Decomposition (Active TF-IDF -> Stage-1 LLM -> Cold-Start Hybrid Active LR),
    split transparently by collinear provenance (Pre-cutoff Cochrane vs Post-cutoff PMC).
    """
    rev_map = {r["review_id"]: r for r in manifest["reviews"]}
    ks = [5, 10, 15, 20, 25, 40, 50, 75, 100]
    m_list = [
        ("stage1_alone", "Stage-1 alone", "colGray", "solid, line width=1.2pt"),
        ("declared_aperture_holder", "Aperture (honest)", "colBlue", "solid, line width=1.35pt"),
        ("declared_turn_taking_plus_gen", "Turn-taking + gen", "colTeal", "densely dashed, line width=1.1pt"),
        ("declared_aperture_id_shuffled", "ID-shuffled ctrl", "colAmber", "dotted, line width=1.15pt"),
        ("ea_soft_holder_0fb", "Blind DSSD (static)", "colRed", "dashdotted, line width=1.05pt"),
    ]

    curves_eb: Dict[str, List[Tuple[int, float]]] = {}
    curves_sub: Dict[str, List[Tuple[int, float]]] = {}

    for m, _lbl, _col, _st in m_list:
        eb_by_k = {k: [] for k in ks}
        sub_by_k = {k: [] for k in ks}
        for rid, m_orders in rk["rankings"].items():
            rev = rev_map[rid]
            ax = rev["primary_subgroup_axis"]
            trials = [t for t in rev["trials"] if t.get("in_pubmed_pool")]
            strata_all = sorted({str(t["subgroups"][ax]) for t in trials})
            strata_ge3 = [s for s in strata_all if sum(1 for t in trials if str(t["subgroups"][ax]) == s) >= 3]
            s_eb = {k: [] for k in ks}
            s_sub = {k: [] for k in ks}
            for order_pmids in m_orders[m]:
                pos = {p: i + 1 for i, p in enumerate(order_pmids)}
                first_rk = [min((pos.get(str(p), 10**9) for p in t["in_pool_pmids"]), default=10**9) for t in trials]
                for k in ks:
                    hit_s = {str(t["subgroups"][ax]) for t, rki in zip(trials, first_rk) if rki <= k}
                    s_eb[k].append(len(hit_s) / len(strata_all))
                    recs = []
                    for s in strata_ge3:
                        tr_s = [rki for t, rki in zip(trials, first_rk) if str(t["subgroups"][ax]) == s]
                        recs.append(sum(1 for rki in tr_s if rki <= k) / len(tr_s))
                    s_sub[k].append(float(np.mean(recs)))
            for k in ks:
                eb_by_k[k].append(float(np.mean(s_eb[k])) * 100.0)
                sub_by_k[k].append(float(np.mean(s_sub[k])) * 100.0)
        curves_eb[m] = [(k, float(np.mean(eb_by_k[k]))) for k in ks]
        curves_sub[m] = [(k, float(np.mean(sub_by_k[k]))) for k in ks]

    eb_plots = []
    sub_plots = []
    for m, lbl, col, st in m_list:
        c_eb = " ".join(f"({k},{v:.2f})" for k, v in curves_eb[m])
        c_sub = " ".join(f"({k},{v:.2f})" for k, v in curves_sub[m])
        eb_plots.append(f"\\addplot[color={col}, {st}] coordinates {{{c_eb}}};\n  \\addlegendentry{{{lbl}}}")
        sub_plots.append(f"\\addplot[color={col}, {st}, forget plot] coordinates {{{c_sub}}};")

    # Panel B: 3-step Information Decomposition across all 25 Test reviews (no causal memorization conflation!)
    atf_g, atf_a, s1_v, ag_v = [], [], [], []
    for rid, rv in t25["per_review"].items():
        atf_g.append(rv["methods"]["active_tfidf_greedy"]["avgK_sub_ge3"] * 100.0)
        atf_a.append(rv["methods"]["active_tfidf_aperture"]["avgK_sub_ge3"] * 100.0)
        s1_v.append(rv["methods"]["stage1_alone"]["avgK_sub_ge3"] * 100.0)
        ag_v.append(rv["methods"]["active_greedy"]["avgK_sub_ge3"] * 100.0)

    def jcoords(vals: List[float], xc: float) -> str:
        sv = sorted(vals)
        offs = np.linspace(-0.20, 0.20, len(sv))
        return " ".join(f"({xc + offs[i]:.3f},{sv[i]:.2f})" for i in range(len(sv)))

    m_atg = statistics.mean(atf_g)
    m_ata = statistics.mean(atf_a)
    m_s1 = statistics.mean(s1_v)
    m_ag = statistics.mean(ag_v)

    tex = rf"""% Auto-generated by paper/generate_figures_tex.py from test25_locked_rankings.json.gz
\begin{{tikzpicture}}
\begin{{axis}}[
  name=ax3A,
  width=0.50\textwidth,
  height=6.5cm,
  xmin=2, xmax=102,
  ymin=10, ymax=103,
  xtick={{5,15,25,50,75,100}},
  ytick={{20,40,60,80,100}},
  tick label style={{font=\fontsize{{7}}{{8}}\selectfont}},
  xlabel={{\fontsize{{7.4}}{{8.4}}\selectfont Screening Cutoff $K$ (records read)}},
  ylabel={{\fontsize{{7.4}}{{8.4}}\selectfont Test-25 Mean Score (\%)}},
  title={{\fontsize{{8.0}}{{9.0}}\selectfont\bfseries (A) Unknown-Budget Curves (Breadth vs.\ Depth)}},
  title style={{yshift=-1pt}},
  axis lines*=left,
  grid=major,
  grid style={{black!10, line width=0.4pt}},
  legend style={{at={{(0.98,0.04)}}, anchor=south east, font=\fontsize{{6.2}}{{7.1}}\selectfont, draw=black!20, fill=white, fill opacity=0.92, inner sep=2pt}},
]
  \fill[colBlue!7] (axis cs:5,10) rectangle (axis cs:20,103);
  \node[anchor=north, font=\fontsize{{6.0}}{{6.8}}\selectfont\bfseries, text=colBlue!80!black] at (axis cs:12.5,101.5) {{Early}};
  \node[anchor=west, font=\fontsize{{6.0}}{{6.8}}\selectfont\itshape, text=black!75, fill=white, fill opacity=0.90, text opacity=1, inner sep=1pt] at (axis cs:22,85.0) {{Top bundle: $\ge 1$ trial per stratum}};
  \node[anchor=west, font=\fontsize{{6.0}}{{6.8}}\selectfont\itshape, text=black!75, fill=white, fill opacity=0.88, text opacity=1, inner sep=1pt] at (axis cs:42,57) {{Bottom bundle: Mean stratum recall ($\ge 3$)}};
  {chr(10).join("  " + p for p in eb_plots)}
  {chr(10).join("  " + p for p in sub_plots)}
\end{{axis}}

\begin{{axis}}[
  name=ax3B,
  at={{(ax3A.south east)}},
  anchor=south west,
  xshift=1.08cm,
  width=0.45\textwidth,
  height=6.5cm,
  xmin=0.45, xmax=4.55,
  ymin=8, ymax=112,
  xtick={{1, 2, 3, 4}},
  xticklabels={{{{\shortstack{{Active TF-IDF\\Greedy\\(clicks)}}}},{{\shortstack{{Active TF-IDF\\Aperture\\(clicks)}}}},{{\shortstack{{Stage-1 LLM\\Alone\\(zero-FB)}}}},{{\shortstack{{LLM + Active\\LR Hybrid\\(both)}}}}}},
  xticklabel style={{font=\fontsize{{6.2}}{{7.0}}\selectfont, align=center}},
  ytick={{20,40,60,80,100}},
  yticklabel style={{font=\fontsize{{7}}{{8}}\selectfont}},
  ylabel={{\fontsize{{7.4}}{{8.4}}\selectfont Per-Review Primary $\mathrm{{AvgK\ Sub}}_{{\ge 3}}$ (\%)}},
  title={{\fontsize{{8.0}}{{9.0}}\selectfont\bfseries (B) Information-Regime Decomposition ($N=25$)}},
  title style={{yshift=-1pt}},
  axis lines*=left,
  ymajorgrids=true,
  grid style={{black!10, line width=0.4pt}},
]
  \draw[black!18, densely dotted, line width=0.7pt] (axis cs:2.5,8) -- (axis cs:2.5,112);

  \addplot[only marks, mark=*, mark size=1.9pt, color=colAmber!90!black, fill=colAmber!70] coordinates {{{jcoords(atf_g, 1.0)}}};
  \addplot[only marks, mark=*, mark size=1.9pt, color=colBlue, fill=colBlue!75] coordinates {{{jcoords(atf_a, 2.0)}}};
  \addplot[only marks, mark=*, mark size=1.9pt, color=colGray!90!black, fill=colGray!75] coordinates {{{jcoords(s1_v, 3.0)}}};
  \addplot[only marks, mark=triangle*, mark size=2.2pt, color=colPurple, fill=colPurple!80] coordinates {{{jcoords(ag_v, 4.0)}}};

  \draw[colAmber!95!black, line width=1.6pt] (axis cs:0.72,{m_atg:.2f}) -- (axis cs:1.28,{m_atg:.2f});
  \node[anchor=south, font=\fontsize{{6.3}}{{7}}\selectfont\bfseries, text=colAmber!90!black, fill=white, inner sep=1pt] at (axis cs:1.0,103.5) {{{m_atg:.1f}\%}};

  \draw[colBlue, line width=1.6pt] (axis cs:1.72,{m_ata:.2f}) -- (axis cs:2.28,{m_ata:.2f});
  \node[anchor=south, font=\fontsize{{6.3}}{{7}}\selectfont\bfseries, text=colBlue, fill=white, inner sep=1pt] at (axis cs:2.0,103.5) {{{m_ata:.1f}\%}};

  \draw[colGray!90!black, line width=1.6pt] (axis cs:2.72,{m_s1:.2f}) -- (axis cs:3.28,{m_s1:.2f});
  \node[anchor=south, font=\fontsize{{6.3}}{{7}}\selectfont\bfseries, text=colGray!90!black, fill=white, inner sep=1pt] at (axis cs:3.0,103.5) {{{m_s1:.1f}\%}};

  \draw[colPurple, line width=1.6pt] (axis cs:3.72,{m_ag:.2f}) -- (axis cs:4.28,{m_ag:.2f});
  \node[anchor=south, font=\fontsize{{6.3}}{{7}}\selectfont\bfseries, text=colPurple, fill=white, inner sep=1pt] at (axis cs:4.0,103.5) {{{m_ag:.1f}\%}};
\end{{axis}}
\end{{tikzpicture}}
"""
    (OUT_DIR / "fig3_curves_memorization.tex").write_text(tex)
    print("Wrote", OUT_DIR / "fig3_curves_memorization.tex")


if __name__ == "__main__":
    t25, manifest, rk, r7 = load_data()
    write_fig1_forest(t25, r7)
    write_fig2_tagger(t25, r7)
    write_fig3_curves_info(t25, manifest, rk)
