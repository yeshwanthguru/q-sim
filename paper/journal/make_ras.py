"""Generate the Elsevier (elsarticle) version of the paper for Robotics and Autonomous Systems.

Usage (from the repository root):  python paper/journal/make_ras.py
Reads  paper/arxiv_submission/main.tex, paper/journal/abstract_250.txt, paper/journal/keywords.txt
Writes paper/journal/main_ras.tex   (compile with: cd paper/journal && pdflatex main_ras.tex, twice)

The body of the paper is copied unchanged, so rerun this script after any edit to the arXiv version. Fill in the
two TODO items in the front matter (corresponding-author e-mail and affiliation city) before submitting.
Highlights are in highlights.txt (Elsevier wants them as a separate file)."""
import re

SRC = "paper/arxiv_submission/main.tex"
s = open(SRC, encoding="utf-8").read()
abstract = " ".join(open("paper/journal/abstract_250.txt", encoding="utf-8").read().split())
keywords = [k.strip() for k in open("paper/journal/keywords.txt", encoding="utf-8").read().split(";") if k.strip()]

body_start = s.index("\\end{abstract}") + len("\\end{abstract}")
body = s[body_start:s.index("\\end{document}")]
body = re.sub(r"\n\\medskip\\noindent\\textbf\{Keywords:\}[^\n]*\n", "\n", body, count=1)

title = ("Quantum robotics in the control loop: when does a quantum planner pay off? "
         "A latency- and noise-aware study with a small hardware validation")

PRE = r"""\documentclass[preprint,12pt]{elsarticle}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{lmodern}
\usepackage{amsmath,amssymb}
\usepackage{booktabs,array,tabularx}
\usepackage{graphicx}
\usepackage{url}
\usepackage{hyperref}
\graphicspath{{../arxiv_submission/}}
\newcommand{\code}[1]{\texttt{\detokenize{#1}}}
\journal{Robotics and Autonomous Systems}

\begin{document}
\begin{frontmatter}
\title{@@TITLE@@}
\author[a]{Yeshwanth Guru\corref{cor1}}
\cortext[cor1]{Corresponding author}
% TODO: put the e-mail address you can actually read in the next line (it is published with the article)
\ead{TODO@example.com}
\affiliation[a]{organization={Amrita Vishwa Vidyapeetham},
            country={India}}  % TODO: add city (and department) before submitting
\begin{abstract}
@@ABSTRACT@@
\end{abstract}
\begin{keyword}
@@KEYWORDS@@
\end{keyword}
\end{frontmatter}
"""
pre = (PRE.replace("@@TITLE@@", title).replace("@@ABSTRACT@@", abstract)
       .replace("@@KEYWORDS@@", " \\sep ".join(keywords)))

data_avail = r"""\section*{Data availability}
All code, instance seeds and raw results, including the IBM job logs, are available at
\url{https://github.com/yeshwanthguru/q-sim} and are archived on Zenodo at \url{https://doi.org/10.5281/zenodo.24807474}.
"""
marker = "\\begin{thebibliography}"
assert marker in body
body = body.replace(marker, data_avail + "\n" + marker, 1)
open("paper/journal/main_ras.tex", "w", encoding="utf-8", newline="\n").write(pre + body.strip("\n") + "\n\n\\end{document}\n")
print("wrote paper/journal/main_ras.tex")
