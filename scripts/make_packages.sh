#!/usr/bin/env bash
# Build the two submission packages into dist/:
#   overleaf_package.zip   manuscript, supplement, cover letter, figures, tables (upload to Overleaf as a new project)
#   reviewer_package.zip   anonymised code, configurations, registration hashes and aggregate results
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/dist"; WORK="$(mktemp -d)"
mkdir -p "$OUT"

# ---------------------------------------------------------------- Overleaf
O="$WORK/overleaf_package"; mkdir -p "$O"
cd "$ROOT/paper/jbi"
cp manuscript.tex supplement.tex cover_letter.tex numbers.tex references.bib manuscript.bbl supplement_features.tex highlights.txt ethics_statement.tex ethics_body.tex ethics_statement.pdf "$O/"
cp -r submission "$O/"
cp manuscript.pdf supplement.pdf cover_letter.pdf "$O/"
cp -r tables figures "$O/"
cat > "$O/README.txt" <<'TXT'
Overleaf: New Project > Upload Project > choose this zip. Set the main document to manuscript.tex
(Menu > Main document) and the compiler to pdfLaTeX. Compile supplement.tex and cover_letter.tex the
same way by switching the main document. numbers.tex, tables/ and figures/ are generated from the result
files by paper/jbi/build.py in the code repository; do not edit them by hand.
TXT
(cd "$WORK" && rm -f "$OUT/overleaf_package.zip" && zip -qr "$OUT/overleaf_package.zip" overleaf_package)

# ---------------------------------------------------------------- reviewers (anonymised)
R="$WORK/reviewer_package"; mkdir -p "$R/paper/jbi" "$R/paper/integrated"
cd "$ROOT"
cp -r src configs colab tests registration pyproject.toml LICENSE .gitignore "$R/"
mkdir -p "$R/results" && cp -r results/real "$R/results/"
cp paper/jbi/build.py paper/jbi/numbers.json "$R/paper/jbi/"
cp -r paper/jbi/tables paper/jbi/figures "$R/paper/jbi/"
cp paper/integrated/part1_studies.csv "$R/paper/integrated/"
cp scripts/reviewer_README.md "$R/README.md"
find "$R" -name "__pycache__" -type d -prune -exec rm -r {} +
find "$R" -name "*.egg-info" -type d -prune -exec rm -r {} +
# remove author, institution and repository identifiers from every text file
grep -rIlE "rogerpanel|Ajibola|Anaedevha|uhb\.edu|MEPhI|Hafr|claude\.ai" "$R" | while read -r f; do
  sed -i -E 's#https://github\.com/rogerpanel/[A-Za-z0-9._-]+#https://anonymous.4open.science/r/ANONYMOUS#g; s#rogerpanel/[A-Za-z0-9._-]+#anonymous/repository#g; s#rogerpanel#anonymous#g; s#Aminat Abiola Ajibola( and contributors)?#Anonymous Authors#g; s#Ajibola|Anaedevha#Anonymous#g; s#[A-Za-z0-9._-]+@uhb\.edu\.sa#anonymous@example.org#g; s#MEPhI|Hafr Al-Batin#anonymous#g; s#https://claude\.ai/[A-Za-z0-9/_-]+##g' "$f"
done
if grep -rIlE "rogerpanel|Ajibola|Anaedevha|uhb\.edu|MEPhI|Hafr|claude\.ai|gmail|robustidps|rogernick" "$R"; then echo "identifier left in the files above" >&2; exit 1; fi
if grep -rIlE "participant_id|Participant_ID" "$R/results" "$R/registration"; then echo "participant-level data in results" >&2; exit 1; fi
(cd "$WORK" && rm -f "$OUT/reviewer_package.zip" && zip -qr "$OUT/reviewer_package.zip" reviewer_package)
ls -lh "$OUT"
