# Submission package (Computers in Biology and Medicine)

| File | What it is |
|---|---|
| `manuscript.tex` / `manuscript.pdf` | Research Paper (elsarticle; structured abstract 247 words (limit 250); about 5,100 words of body text; 5 tables, 3 figures; 42 references) |
| `supplement.tex` / `supplement.pdf` | Supplementary material (scoping audit, registration record, features, full tables, TRIPOD+AI, licence statement) |
| `cover_letter.tex` / `cover_letter.pdf` | Cover letter |
| `highlights.txt` | Five highlights, each at most 85 characters |
| `references.bib` | Bibliography |
| `build.py` | Regenerates `numbers.tex`, `tables/` and `figures/` from `results/real/` |

## Rebuild

```bash
python paper/jbi/build.py
```

```bash
cd paper/jbi && pdflatex supplement && pdflatex supplement && pdflatex manuscript && bibtex manuscript && pdflatex manuscript && pdflatex manuscript && pdflatex cover_letter
```

The supplement is compiled first because the manuscript reads its table and section numbers.
No number in the manuscript is typed by hand: scalars come from `numbers.tex` (macros `\N...`).

## Before submitting (authors)

1. **Journal quartile.** Confirm the current JCR quartile of Computers in Biology and Medicine. The fallback is Journal of Clinical Epidemiology (3,000-word version).
2. **References to verify.** `danylenko2026` (check the full author list) and the three arXiv preprints (`parashar2026`, `yeh2026`, `ishikawa2026`: check whether a published version now exists). Also `garciaceja2025` (OBF-Psychiatric, Scientific Data): check the author list, volume, article number and DOI against the publisher page. It is marked in `references.bib`. All other entries are well-known papers, but check each DOI once in the proof.
3. **Scoping audit (Supplement S1).** 24 of the 28 entries were extracted from abstracts only. Either check them against the full texts or leave the section labelled as provisional, as it is now.
4. **AI declaration.** Fill in the tool name in the "Declaration of generative AI" section of `manuscript.tex`.
5. **Affiliations.** Add departments and postal addresses.
6. **Archive.** Create a Zenodo release of the repository and add its DOI to "Data and code availability".
