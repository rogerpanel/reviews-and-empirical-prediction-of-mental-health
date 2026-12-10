# JBI submission package

| File | What it is |
|---|---|
| `manuscript.tex` / `manuscript.pdf` | Research Paper (elsarticle; structured abstract 293 words; about 4,400 words of body text; 5 tables, 5 figures; 36 references) |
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

1. **Journal quartile.** Confirm on the current JCR that JBI is Q1 for 2025. If not, the fallback is IJMI or JCE (3,000-word version).
2. **Reference to verify.** `garciaceja2025` (OBF-Psychiatric, Scientific Data): check the author list, volume, article number and DOI against the publisher page. It is marked in `references.bib`. All other entries are well-known papers, but check each DOI once in the proof.
3. **Scoping audit (Supplement S1).** 24 of the 28 entries were extracted from abstracts only. Either check them against the full texts or leave the section labelled as provisional, as it is now.
4. **AI declaration.** Fill in the tool name in the "Declaration of generative AI" section of `manuscript.tex`.
5. **Affiliations.** Add departments and postal addresses.
6. **Archive.** Create a Zenodo release of the repository and add its DOI to "Data and code availability".
7. **E-DAIC.** The transport analysis to E-DAIC was not run (no data). It is listed as a limitation; nothing in the paper depends on it.
