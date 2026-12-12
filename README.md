# Team 13 — research blog

Open `index.html` in a browser. The site has no external JavaScript dependencies.

## GitHub Pages
1. Create a new public repository after confirming the team agrees to public publication.
2. Upload the contents of this directory (not the containing directory) to the repository root.
3. In Settings → Pages, select Deploy from a branch, main, /(root), and Save.
4. Open the published page and test all figures, appendix tables, and downloads before submitting the public URL.

Before publication: confirm AI tool attribution and the precise data retrieval date; check data provider terms; confirm all team members approve the public byline and release of code. Archived numerical outputs and corrected source code were taken from the supplied project files; no fresh pipeline run or live deployment was performed for this preview.

## Caption alignment
Original manuscript Figures 1–7 (including 4A and 4B) and Tables 1–3 retain their numbering. Additional presentation figures and duplicate summary tables use S labels. The 18 appendix tables retain the manuscript designations; the two A2D sensitivity panels have unique anchor IDs.

## Final editorial review
Eleven numbered equations and clickable cross-references; bibliography anchors and appendix deep links. Supplementary Tables S3-S4 report archived Energy contrast and Stage 3 alpha evidence. The supplied code matches the corrected source byte-for-byte; the three supplied input CSV hashes match the archived manifest. Confirm the precise AI tool names and actual contributions with all team members before publishing. Add confirmed attribution to Section 2.5, confirm retrieval date and data-sharing terms, and test the public URL.

## Mathematical typography and limitations
All eleven equations are pre-rendered as scalable SVG from LaTeX via MathJax; no external equation service or font download is required. LaTeX source is retained in the HTML data-latex attributes. Section 4.3 restores the manuscript's three limitation categories and the causal interpretation caveat.

## Interactive figures
Nine figures now display interactive charts in place, with controls above the plots. Figure 3 shows both panels with shared industry controls. The remaining three supplementary figures stay static. Original images are retained as fallbacks and for printing. Plotly is bundled locally; charts need no network or Python server. The chart data use archived numerical outputs and the supplied input data (SHA-256 matched manifest). The original rolling estimation routine was rerun and all 5,040 archived rolling coefficients and R² values matched. Confidence bands use the original ±1.96 HAC SE. Wealth/volatility and the CMA adjusted scatter are recomputed from the original monthly data. Interactive views are complementary and may show extra metrics (e.g. all seven model specifications). No complete new pipeline execution or public deployment was performed for this revision.

## Manuscript alignment
Restores manuscript Sections 1–4 and subsections 2.1–2.5, 3.1–3.3, 4.1–4.4. Keeps prior reference numbering and website supplements. The 12 original Q–Q plots are included in reproducibility/qq-diagnostics.zip. No models were refitted in this content revision.
