#!/usr/bin/env bash
# Zip cached eval score maps on TIDE so they can be re-scored on a laptop without a GPU
# (plan V7: shattered-pane miss analysis and pane-threshold sweep).
#
#   bash scripts/tide/pack_eval_cache.sh                 # E13_s0 E13_s1 E13_s2
#   bash scripts/tide/pack_eval_cache.sh E13_s0 E7_s0    # chosen runs
#
# Writes $GC_ROOT/eval_cache_<date>.zip with paths relative to $OUT_ROOT (evals/<run>/...).
# Download it from the JupyterHub file browser, then locally:
#   unzip -o eval_cache_<date>.zip -d outputs/
# Missing files are reported and skipped, so a run not yet scored on a set still packs.
set -euo pipefail
source "$(dirname "$0")/env.sh"

RUNS=("$@"); [ ${#RUNS[@]} -gt 0 ] || RUNS=(E13_s0 E13_s1 E13_s2)
CACHE_FILES=(panes_curtainwall_tzb panes_facade_intact panes_broken_pane_valid valid)
ZIP="$GC_ROOT/eval_cache_$(date +%Y-%m-%d).zip"

cd "$OUT_ROOT"
files=(); missing=()
for run in "${RUNS[@]}"; do
    d="evals/$run"
    [ -d "$d" ] || { missing+=("$d/"); continue; }
    for c in "${CACHE_FILES[@]}"; do
        for ext in npz json; do
            f="$d/cache/$c.$ext"
            if [ -f "$f" ]; then files+=("$f"); else missing+=("$f"); fi
        done
    done
    # run_eval's summaries (json/csv/md next to cache/) for checking local scores against TIDE's
    while IFS= read -r -d '' f; do files+=("$f"); done \
        < <(find "$d" -maxdepth 1 -type f \( -name '*.json' -o -name '*.csv' -o -name '*.md' \) -print0)
done

[ ${#files[@]} -gt 0 ] || { echo "nothing found under $OUT_ROOT/evals for: ${RUNS[*]}"; exit 1; }
rm -f "$ZIP"
if command -v zip > /dev/null; then
    zip -q -0 "$ZIP" "${files[@]}"   # .npz is already compressed
else
    "$PY" - "$ZIP" "${files[@]}" <<'EOF'
import sys, zipfile
with zipfile.ZipFile(sys.argv[1], "w", zipfile.ZIP_STORED) as z:
    for f in sys.argv[2:]:
        z.write(f, f)
EOF
fi

echo "packed ${#files[@]} files:"; printf '  %s\n' "${files[@]}"
[ ${#missing[@]} -eq 0 ] || { echo "not found (skipped):"; printf '  %s\n' "${missing[@]}"; }
echo "wrote $ZIP ($(du -h "$ZIP" | cut -f1))"
