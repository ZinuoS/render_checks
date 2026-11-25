#!/bin/bash
# Record of the re-score of the headline comparisons at 1, 2 and 5 mm tiles (public segments only).
# The maps are not published; set T (ir-truth-9um/data), V (map root) and PY to rerun on your own.
cd "$(dirname "$0")/.."
PY=${PY:-python}; T=${T:?path to ir-truth-9um/data}; V=${V:?root holding the maps}; W=$V/e74
CK="--ink $T/truth_ink.png --noink $T/truth_noink.png --valid $T/valid.png --px-um 8.64 --nshift 0"
LB="--labels $V/e64/p9b_125754_labels_ds4.tif --mask $V/e64/p9b_125754_teacher_ds4.tif --px-um 9.604 --fit resize --nshift 0"
$PY tests/test_synthetic.py 2>&1 | tail -1
$PY -c "
import tifffile,numpy as np,sys
for f in sys.argv[1:]:
    a=tifffile.imread(f); print(f.split('/')[-2]+'/'+f.split('/')[-1], a.dtype, a.shape, 'distinct', len(np.unique(a[::7,::7])))" $W/nb/argus_fwd_k+0.tif $W/nb/reader_fwd_k+0.tif $W/nb/argus_fwd_mean3.tif $W/ct/argus_fwd_k+0.tif $V/e73b/p9b_125754/cen_forward_k+0.tif
r(){ n=$1; shift; for t in 1 2 5; do echo "== $n tile $t mm"; $PY -W ignore -m render_checks.paired_score "$@" --tile-mm $t | grep -E 'tiles|A - B|^A:|^B:' | sed -n '1p;2p;3p;4p' ; done; }
r E74_nb_argus-reader --a $W/nb/argus_fwd_k+0.tif --b $W/nb/reader_fwd_k+0.tif $LB
r E74_nb_mean3-k0 --a $W/nb/argus_fwd_mean3.tif --b $W/nb/argus_fwd_k+0.tif $LB
r E74_ct_argus-reader --a $W/ct/argus_fwd_k+0.tif --b $W/ct/reader_fwd_k+0.tif $CK
r E74_ct_mean3-k0 --a $W/ct/argus_fwd_mean3.tif --b $W/ct/argus_fwd_k+0.tif $CK
r E73b_nb --a $V/e73b/p9b_125754/cen_forward_k+0.tif --b $V/e73b/p9b_125754/unc_forward_k+0.tif $LB
r E73_ct --a $V/e73/ctrl_a1/cen_forward_k+0.tif --b $V/e73/ctrl_a1/unc_forward_k+0.tif $CK
r E70_ct --a $V/e70/control_a2/snapped_forward_canvas.tif --b $V/e70/control_a2/unsnapped_forward_canvas.tif $CK
r DIR_flipped --a $V/e69c/R_forward_canvas.tif --b $V/e69c/R_reverse_canvas.tif $CK
echo '## rescore done'
