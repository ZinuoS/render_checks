#!/bin/bash
# Real-data checks on public segments (0343P camera truth, 0009B 125754 labels).
# Paths are for one cluster layout: set T (ir-truth-9um/data), V (map root) and PY to your own.
cd "$(dirname "$0")/.."
PY=${PY:-python}; T=${T:?path to ir-truth-9um/data}; V=${V:?root holding the maps}
K="--ink $T/truth_ink.png --noink $T/truth_noink.png --valid $T/valid.png --px-um 8.64"
echo '## synthetic'; $PY tests/test_synthetic.py | tail -1
echo '## centring k0 - uncentred, camera truth'; $PY -m render_checks.paired_score --a $V/e73/ctrl_a1/cen_forward_k+0.tif --b $V/e73/ctrl_a1/unc_forward_k+0.tif $K --nshift 100
echo '## snapped - unsnapped, camera truth'; $PY -m render_checks.paired_score --a $V/e70/control_a2/snapped_forward_canvas.tif --b $V/e70/control_a2/unsnapped_forward_canvas.tif $K --nshift 100
echo '## direction, organisers volume'; $PY -m render_checks.layer_order_check maps --forward $V/e73/ctrl_a1/unc_forward_k+0.tif --reverse $V/e73/ctrl_a1/unc_reverse_k+0.tif $K
echo '## direction, our render with the normal flipped'; $PY -m render_checks.layer_order_check maps --forward $V/e69c/R_forward_canvas.tif --reverse $V/e69c/R_reverse_canvas.tif $K
echo '## centring k0 - uncentred, 0009B labels'; $PY -m render_checks.paired_score --a $V/e73b/p9b_125754/cen_forward_k+0.tif --b $V/e73b/p9b_125754/unc_forward_k+0.tif --labels $V/e64/p9b_125754_labels_ds4.tif --mask $V/e64/p9b_125754_teacher_ds4.tif --px-um 9.604 --fit resize --nshift 0
