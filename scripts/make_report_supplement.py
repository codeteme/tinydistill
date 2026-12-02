"""Write the report's supplementary.tex from the committed results (Gemini judge, Experiments 6 and 7).

Run from anywhere: python scripts/make_report_supplement.py --out path/to/ece661_report/supplementary.tex
The LaTeX project needs figures/experiment_7_curves.pdf, figures/gemini_differences_exp6_temperature.pdf and
figures/gemini_differences_exp7_temperature.pdf (from scripts/plot_experiment_7_curves.py and
scripts/plot_gemini_differences.py). Regenerate the file rather than editing its tables by hand.
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
_parser = argparse.ArgumentParser(description="Write supplementary.tex for the report.")
_parser.add_argument("--out", required=True, help="path of the supplementary.tex to write")
OUT = Path(_parser.parse_args().out)
sys.path.insert(0, str(REPO / "src"))
from gemini_eval import CRITERIA, paired_difference, prompt_means  # noqa: E402

G = REPO / "results/gemini_judge"


def summary(d):
    return {r["config"]: r for r in json.loads((G / d / "summary.json").read_text(encoding="utf-8"))}


S6, S7, S07, REF = summary("experiment_6"), summary("experiment_7"), summary("temperature_0.7"), summary("references")
S6T1 = summary("experiment_6_T1")
E6 = REPO / "results/experiment6"
FULL_T2 = json.loads((E6 / "experiment_6_full.json").read_text(encoding="utf-8"))
FULL_T1 = json.loads((E6 / "experiment_6_t1.json").read_text(encoding="utf-8"))
SPLIT_T1 = json.loads((E6 / "experiment_6_t1_split.json").read_text(encoding="utf-8"))["split_at_T1"]
EXP6 = ["nckd_only", "top10_bucket", "top100_bucket", "top10", "top100"]


def esc(text):
    out = []
    for ch in text:
        out.append({"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
                    "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}.get(ch, ch))
    return "".join(out)


def arm(name):
    return r"\arm{" + name.replace("_", r"\_") + "}"


def score_row(label, r, extra=True):
    cells = [f"{r[c + '_mean']:.2f} $\\pm$ {r[c + '_sd']:.2f}" for c in CRITERIA]
    tail = [f"{r['mean_tokens']:.0f}", f"{r['ended_share'] * 100:.0f}\\%"] if extra else []
    return " & ".join([label] + cells + tail) + r" \\"


def diff_cell(d):
    text = f"{d['diff']:+.2f} [{d['low']:+.2f}, {d['high']:+.2f}]".replace("-", "$-$")
    return r"\textbf{" + text + "}" if d["low"] > 0 or d["high"] < 0 else text


def diff_row(label, d):
    return " & ".join([label] + [diff_cell(d[c]) for c in CRITERIA]) + r" \\"


HEAD = r" & Grammar & Creativity & Consistency & Plot & Tokens & Ended \\"
DHEAD = r"Comparison & Grammar & Creativity & Consistency & Plot \\"

pm = {
    ("6", a): prompt_means(G / "experiment_6", a) for a in ["baseline", "nckd_only", "top10_bucket", "top100_bucket", "top10", "top100"]
}
pm.update({("6T1", a): prompt_means(G / "experiment_6_T1", a) for a in EXP6})
pm[("6T1", "baseline")] = pm[("6", "baseline")]
pm.update({("7", a): prompt_means(G / "experiment_7", a) for a in ["classical_kd", "reverse_kl", "on_policy_w0", "on_policy"]})
pm.update({("0.7", a): prompt_means(G / "temperature_0.7", a)
           for a in ["baseline", "classical_kd", "reverse_kl", "on_policy_w0", "on_policy"]})

L = []
L.append(r"""% Supplementary material for the ECE 661 Project 6 report. Compile separately from main.tex.
% Generated from results/gemini_judge/ by a script; regenerate rather than edit the tables by hand.
\documentclass{article}
\usepackage[preprint]{neurips_2026}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage{hyperref}
\usepackage{booktabs}
\usepackage{amsmath}
\usepackage{microtype}
\usepackage{graphicx}
\usepackage{float}
\usepackage{xcolor}
\makeatletter
\renewcommand{\@noticestring}{ECE 661 course project, Fall 2026. Supplementary material.}
\makeatother
\renewcommand{\thesection}{S\arabic{section}}
\renewcommand{\thetable}{S\arabic{table}}
\renewcommand{\thefigure}{S\arabic{figure}}
\newcommand{\arm}[1]{\texttt{#1}}

\title{Supplementary Material: Do Classic Distillation Findings Transfer to Tiny Language Models?}
\author{Temesgen Tewolde \And Sung-Tse Wu \And Isaac Vergara}

\begin{document}
\maketitle

This supplement holds detail for Experiments 6--7 and the story-quality evaluation. Section numbers S1--S5 are the
ones cited in the main text. All numbers come from \texttt{results/gemini\_judge/} and \texttt{results/experiment6/},
\texttt{results/experiment7/} in the project repository.
""")

# S1: judge protocol and check.
L.append(r"""
\section{Story-quality evaluation}
\label{sec:s1}

\paragraph{Prompts.} From the TinyStories validation split we kept the 21{,}944 stories of at least 80 tokens and took
50 evenly spaced ones. Each prompt is a story's first 32 tokens, so most prompts stop mid-sentence and the student
must complete the sentence. The prompts are frozen in \texttt{results/gemini\_judge/eval\_prompts.json}.

\paragraph{Sampling.} Each student continues every prompt once per training seed (seeds 0--2), sampling its full
distribution (no top-$k$ or nucleus truncation) for up to 256 tokens and stopping at the first end-of-story token.
Within 256 tokens, 78\% of the real continuations and 82\% of the teacher's samples end, against 14\% and 17\% within
128 tokens, which is why we did not use 128. The same sampling seeds are used at $T = 1$ and $T = 0.7$, so the two
temperatures are paired by prompt and seed.

\paragraph{Judge.} \texttt{gemini-3.8-flash} through the course's OpenAI-compatible gateway, at temperature 0 with
the lowest reasoning effort it accepts. One call per continuation shows the prompt and the continuation and asks for
a short assessment followed by four integer scores from 1 to 10: grammar, creativity, consistency with the beginning,
and plot. The judge is told that the first sentence is split between prompt and continuation, and not to penalize an
unfinished final sentence. The rubric is in \texttt{docs/gemini\_judge\_rubric.md}. Scoring the students and the
teacher took 3{,}300 calls, and every one returned scores. In the judge check below, 13 of \texttt{gemini-3.8-flash}'s
160 calls returned none and are left out of its means.

\paragraph{Judge check.} Before scoring students, we scored four sources on 20 prompts, twice each, with two
candidate judges. \texttt{gemini-3.8-flash} gave plot scores of 9.4 to real continuations, 6.3 to the 33M teacher's
samples, 2.3 to the pretrained TinyStories-1M, and 1.0 to continuations taken from a different story, so it separates
the sources in the expected order. Scoring the same items twice moved its means by 0.15--0.25, against 0.29--0.36 for
\texttt{gemini-3.5-flash}, so we pinned \texttt{gemini-3.8-flash}. Summary:
\texttt{results/gemini\_judge/judge\_check\_summary.json}.

\paragraph{Statistics.} For each arm we report the mean over seeds of the per-seed mean over 50 stories, $\pm$ the
standard deviation across seeds. Comparisons use the paired difference over the 50 prompts, with each prompt's score
first averaged over seeds, and a 95\% percentile bootstrap interval from 5{,}000 resamples of prompts. The interval
therefore reflects prompt-to-prompt variation, not training-seed variation; the seed SDs in the tables show the
latter.
""")

# S2: full tables.
L.append(r"""
\section{Full story-quality scores}
\label{sec:s2}

\begin{table}[H]
\centering
\caption{Experiment 6, trained and sampled at $T = 1$ (Experiment 6 at $T = 2$ is in Section~\ref{sec:s5}). Mean $\pm$ SD over seeds; ``Tokens'' is the mean continuation length and
``Ended'' the share of continuations that end within 256 tokens.}
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{lcccccc}
\toprule""")
L.append(HEAD + r" \midrule")
L.append(score_row(arm("baseline"), S6["baseline"]))
for a in EXP6:
    L.append(score_row(arm(a), S6T1[a]))
L.append(r"\midrule")
L.append(score_row("33M teacher", REF["teacher_33m"]))
L.append(r"""\bottomrule
\end{tabular}
\end{table}

\begin{table}[H]
\centering
\caption{Experiment 7 and the $\lambda = 0$ baseline at both sampling temperatures. Mean $\pm$ SD over seeds.}
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{lcccccc}
\toprule""")
L.append(HEAD + r" \midrule")
L.append(r"\multicolumn{7}{l}{\emph{Sampled at $T = 1$}} \\")
L.append(score_row(arm("baseline"), S6["baseline"]))
for a in ["classical_kd", "reverse_kl", "on_policy_w0", "on_policy"]:
    L.append(score_row(arm(a), S7[a]))
L.append(score_row("33M teacher", REF["teacher_33m"]))
L.append(r"\midrule")
L.append(r"\multicolumn{7}{l}{\emph{Sampled at $T = 0.7$}} \\")
for a in ["baseline", "classical_kd", "reverse_kl", "on_policy_w0", "on_policy", "teacher_33m"]:
    L.append(score_row(arm(a) if a != "teacher_33m" else "33M teacher", S07[a]))
L.append(r"""\bottomrule
\end{tabular}
\end{table}

\begin{table}[H]
\centering
\caption{Paired differences with 95\% bootstrap intervals over prompts; bold intervals exclude zero.}
\scriptsize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{lcccc}
\toprule""")
L.append(DHEAD + r" \midrule")
def exp6_diffs(key, label):
    L.append(r"\multicolumn{5}{l}{\emph{Experiment 6, trained at " + label + r"}} \\")
    for a in EXP6:
        L.append(diff_row(f"{arm(a)} $-$ {arm('baseline')}", paired_difference(pm[(key, a)], pm[(key, "baseline")])))
    for a in ["top10_bucket", "top100_bucket"]:
        L.append(diff_row(f"{arm(a)} $-$ {arm('nckd_only')}", paired_difference(pm[(key, a)], pm[(key, "nckd_only")])))


exp6_diffs("6T1", "$T = 1$")
for temp, key, base in [("1", "7", ("6", "baseline")), ("0.7", "0.7", ("0.7", "baseline"))]:
    L.append(r"\midrule")
    L.append(r"\multicolumn{5}{l}{\emph{Experiment 7, $T = " + temp + r"$}} \\")
    for a, b in [("reverse_kl", "classical_kd"), ("on_policy", "reverse_kl"), ("on_policy_w0", "reverse_kl"),
                 ("on_policy_w0", "on_policy")]:
        L.append(diff_row(f"{arm(a)} $-$ {arm(b)}", paired_difference(pm[(key, a)], pm[(key, b)])))
    for a in ["classical_kd", "reverse_kl", "on_policy_w0", "on_policy"]:
        L.append(diff_row(f"{arm(a)} $-$ {arm('baseline')}", paired_difference(pm[(key, a)], pm[base])))
L.append(r"""\bottomrule
\end{tabular}
\end{table}
""")

# S2, continued: Experiment 7 sampled at T = 0.7.
L.append(r"""
\paragraph{Experiment 7 sampled at $T = 0.7$.} The main text samples every student at $T = 1$, where a mass-covering
student such as \arm{classical\_kd} looks worst, so we resampled the Experiment 7 arms, the baseline and the teacher
at $T = 0.7$ with the same prompts and sampling seeds (Figure~\ref{fig:s07}). Every arm's grammar rises by about two
points. Reverse KL then trades a grammar lead over forward KL ($+0.89$ $[+0.59, +1.23]$) for lower creativity
($-0.55$ $[-0.69, -0.40]$), and forward KL matches the baseline, so most of reverse KL's lead at $T = 1$ is a lead at
that temperature. On-policy training's lead over reverse KL on data in creativity, consistency and plot holds at
both temperatures. Experiment 6 was not resampled.

\begin{figure}[H]
\centering
\includegraphics[width=\linewidth]{figures/gemini_differences_exp7_temperature.pdf}
\caption{Gemini story-quality scores of the Experiment 7 arms relative to the $\lambda = 0$ baseline sampled at the
same temperature, at $T = 1$ (filled circles) and $T = 0.7$ (open diamonds): the mean paired difference over the 50
prompts, with 95\% bootstrap intervals.}
\label{fig:s07}
\end{figure}
""")

# S3: curves.
L.append(r"""
\section{Experiment 7 training curves and story length}
\label{sec:s3}

\begin{figure}[H]
\centering
\includegraphics[width=\linewidth]{figures/experiment_7_curves.pdf}
\caption{Sample quality during training, measured every 250 steps on 128 fixed validation story starts sampled at
$T = 1$ for up to 128 tokens: (a) the teacher's per-token NLL on the student's samples (every arm starts near 16.4,
off the axis), (b) the share of repeated 4-grams, and (c) the share of samples that end within 128 tokens. Lines are
means over seeds 0--2; bands span the seed minimum and maximum. The dotted line marks step 4{,}000, where
\arm{on\_policy} switches to its own samples; before it, \arm{on\_policy} is identical to \arm{reverse\_kl}. Since
reverse KL on the student's samples equals the teacher's NLL on them minus the student's entropy, the on-policy arms'
lead in panel (a) is partly by construction.}
\label{fig:curves}
\end{figure}

Warmup made no difference: \arm{on\_policy\_w0} matches \arm{on\_policy} within one seed SD on every metric. Its only
cost was a burst of repetition early on, peaking near 10\% of 4-grams at step 500 and settling within about 1{,}000
steps.

\paragraph{The reverse-KL students write longer stories.} Within 128 tokens, the on-policy students almost never end
a story (0.5\%, against 27\% for \arm{classical\_kd}; panel c). The share falls exactly when each arm starts training on
its own samples. Given 256 tokens, they end 26--39\% of stories, so they write longer stories rather than failing to
stop. The cause is not established. Masking the loss after the first end-of-story token is unlikely to explain it,
since the KL is computed over the full vocabulary with no gradient through the sampling. Reverse KL's mode-seeking is
the leading candidate: the end-of-story token has low probability at most positions, and reverse KL on data already
lowers the ending share from 27\% to 6.5\% before any on-policy training. Because the judge does not penalize an
unfinished final sentence, cut-off stories can only lower these arms' plot scores.
""")

# S4: example stories.
prompts = json.loads((G / "eval_prompts.json").read_text(encoding="utf-8"))["prompts"]
PID, SEED = 15, 0
prompt = prompts[PID]
L.append(r"""
\section{Example stories}
\label{sec:s4}

One prompt, chosen by a rule rather than by hand: on seed 0, prompt 15 is the one where every Experiment 7 arm's
average score is closest to that arm's overall mean, so the stories are typical, not the best or worst. Each
continuation follows the prompt mid-sentence. Scores are grammar / creativity / consistency / plot.

\medskip
\noindent\textbf{Prompt.} """ + esc(prompt["prompt"]) + "\n")


def story(title, text):
    paras = [esc(p.strip()) for p in text.strip().split("\n") if p.strip()]
    return ["", r"\paragraph{" + title + "}", r"{\small \ldots{}" +r"\par ".join(paras) + "}"]


L += story("Real continuation (TinyStories validation).", prompt["real_continuation"])
for a in ["classical_kd", "reverse_kl", "on_policy_w0", "on_policy"]:
    row = next(r for r in json.loads((G / f"experiment_7/{a}_seed{SEED}_completions.json").read_text(encoding="utf-8"))
               ["completions"] if r["prompt_id"] == PID)
    sc = json.loads((G / f"experiment_7/{a}_seed{SEED}_scores.json").read_text(encoding="utf-8"))["scores"][str(PID)]["scores"]
    ending = "ended" if row["ended"] else "cut off at 256 tokens"
    title = f"{arm(a)}: {sc['grammar']} / {sc['creativity']} / {sc['consistency']} / {sc['plot']} ({row['tokens']} tokens, {ending})."
    L += story(title, row["completion"])
    L.append(r"\par\smallskip{\small\emph{Judge:} " + esc(sc["assessment"]) + "}")

# S5: Experiment 6 at T = 2.
def mean_split(rows_by_run, arm_name, k):
    vals = [next(r for r in rows_by_run[f"{arm_name}_seed{s}"] if r["k"] == k)["student_mass"] for s in range(3)]
    return sum(vals) / len(vals)


def teacher_mass(rows_by_run, k):
    return next(r for r in rows_by_run["baseline_seed0"] if r["k"] == k)["teacher_mass"]


loss = {2: {r["arm"]: r["val_loss_full_mean"] for r in FULL_T2["summary"]},
        1: {r["arm"]: r["val_loss_full_mean"] for r in FULL_T1["summary"]}}
loss[1]["baseline"] = loss[2]["baseline"]
split = {2: FULL_T2["split_at_T2"], 1: SPLIT_T1}


def judge(table, a):
    r = table[a]
    return sum(r[c + "_mean"] for c in CRITERIA) / len(CRITERIA)


L.append(r"""
\section{Experiment 6 at $T = 2$}
\label{sec:s5}

The main text trains every Experiment 6 arm at $T = 1$, the temperature Experiment 2 found best. We first ran all of
them at $T = 2$, the temperature of Experiment 5's \arm{nckd\_only}, with the same $\lambda = 0.5$, $\beta = 4$, data,
steps and seeds; the $\lambda = 0$ baseline is shared. Table~\ref{tab:s5} sets the two side by side. The diagnostic
is measured at each run's own training temperature, so its two columns are not on one scale: softening to $T = 2$
spreads the teacher's non-target mass, which lowers its top-$k$ share from 0.93 to 0.47 ($k = 10$).

\begin{table}[H]
\centering
\caption{Experiment 6 trained at $T = 2$ and at $T = 1$, means over seeds 0--2. Validation loss is on the full
validation file. The diagnostic is the share of the student's non-target probability on the teacher's top-10 /
top-100 set, at the training temperature. The judge score averages the four criteria, sampled at $T = 1$.}
\label{tab:s5}
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{lcccccc}
\toprule
 & \multicolumn{2}{c}{Val.\ loss} & \multicolumn{2}{c}{Diagnostic} & \multicolumn{2}{c}{Judge} \\
Arm & $T = 2$ & $T = 1$ & $T = 2$ & $T = 1$ & $T = 2$ & $T = 1$ \\
\midrule""")
for a in ["baseline"] + EXP6:
    cells = [f"{loss[2][a]:.3f}", f"{loss[1][a]:.3f}"]
    cells += [f"{mean_split(split[t], a, 10):.2f} / {mean_split(split[t], a, 100):.2f}" for t in (2, 1)]
    cells += [f"{judge(S6, a):.2f}", f"{judge(S6 if a == 'baseline' else S6T1, a):.2f}"]
    L.append(" & ".join([arm(a)] + cells) + r" \\")
L.append(r"\midrule")
L.append(" & ".join(["33M teacher", "--", "--"]
                    + [f"{teacher_mass(split[t], 10):.2f} / {teacher_mass(split[t], 100):.2f}" for t in (2, 1)]
                    + [f"{judge(REF, 'teacher_33m'):.2f}"] * 2) + r" \\")
L.append(r"""\bottomrule
\end{tabular}
\end{table}

\begin{figure}[H]
\centering
\includegraphics[width=\linewidth]{figures/gemini_differences_exp6_temperature.pdf}
\caption{Gemini story-quality scores of the Experiment 6 arms relative to the $\lambda = 0$ baseline, trained at
$T = 2$ (circles) and $T = 1$ (squares), all sampled at $T = 1$: the mean paired difference over the 50 prompts,
with 95\% bootstrap intervals.}
\label{fig:s5}
\end{figure}

At $T = 2$, full NCKD and the bucket arms are 0.09--0.16 nats worse than the baseline on validation loss but beat it
on every judge criterion; at $T = 1$ they match its loss and fall slightly below it in grammar and plot. Moving from
$T = 2$ to $T = 1$ therefore trades story quality for likelihood rather than improving both. The findings that hold
at both temperatures are the ones the main text draws: the bucket arms match full NCKD, and the renormalized arms
are worst on both measures and keep less of their non-target mass on the top-$k$ set than the baseline student.
Table~\ref{tab:s5d} gives the per-criterion differences at $T = 2$; Table~\ref{tab:s5full} has the full scores.

\begin{table}[H]
\centering
\caption{Experiment 6 trained at $T = 2$: paired differences with 95\% bootstrap intervals over prompts; bold
intervals exclude zero.}
\label{tab:s5d}
\scriptsize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{lcccc}
\toprule""")
L.append(DHEAD + r" \midrule")
exp6_diffs("6", "$T = 2$")
L.append(r"""\bottomrule
\end{tabular}
\end{table}

\begin{table}[H]
\centering
\caption{Experiment 6 trained at $T = 2$, sampled at $T = 1$. Mean $\pm$ SD over seeds.}
\label{tab:s5full}
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{lcccccc}
\toprule""")
L.append(HEAD + r" \midrule")
L.append(score_row(arm("baseline"), S6["baseline"]))
for a in EXP6:
    L.append(score_row(arm(a), S6[a]))
L.append(r"""\bottomrule
\end{tabular}
\end{table}
""")

L.append(r"""
\end{document}
""")
OUT.write_text("\n".join(L), encoding="utf-8")
print("wrote", OUT)
