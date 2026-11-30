# Paper draft

NeurIPS-format draft: *Accelerating Communication Rounds in Multiplayer Federated Learning with Dual-OHM* (Algorithm 2, deterministic case).

| File | Content |
| --- | --- |
| `main.tex` | Main text (ends on page 8, before the references; limit set for this draft: 8) |
| `appendix.tex` | Full proofs, auxiliary results, experiment details |
| `references.bib` | Bibliography. Entries other than the two source papers were written from memory and must be checked |
| `figures/` | Copies of the figures from `experiments/alg2_numerics/figures` (branch `alg2-numerical-experiments`) with the in-figure titles cropped |
| `neurips_standin.sty` | Stand-in style with the NeurIPS page geometry and type sizes. **Not the official style file** |
| `main.pdf` | Compiled draft |

## Official style file

Download `neurips_2026.sty` from the NeurIPS website and put it in this folder. `main.tex` detects it and uses it instead of the stand-in; nothing else needs to change. Options (`preprint`, `final`) go on the `\usepackage` line in `main.tex`.

## Build

```
cd paper && latexmk -pdf main.tex
```

It also builds from the repository root (`latexmk -pdf paper/main.tex`).

## Overleaf

GitHub synchronization is an Overleaf premium feature and follows the repository's default branch (`main`), so this folder has to be merged into `main` first.

1. Overleaf: Account Settings, link your GitHub account.
2. New Project, Import from GitHub, choose `pearl-dual-ohm`.
3. In the project menu set the main document to `paper/main.tex`.
4. Afterwards use Integrations, GitHub to pull and push. Synchronization is manual, not automatic.

## Correspondence with the project notes

Theorems A, B, C and Lemmas 1, 2 keep their names from the notes. Proposition 1 of the paper is the quoted Dual-OHM result, so Properties 1-3 of the notes are Propositions 2-4 here and Proposition 4 of the notes is Proposition 5.
