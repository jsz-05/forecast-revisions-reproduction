"""A two-transpose array-path correction; no checkpoint or observation-mask edits."""
from moirai2_predictor import Moirai2Predictor, TimeFirstCausalMean, ROOT
from uni2ts.transform.imputation import CausalMeanImputation
from gluonts.transform.feature import CausalMeanValueImputation
import json
import numpy as np
import pandas as pd

x = np.r_[np.arange(256, dtype=np.float32), np.full(8, np.nan, dtype=np.float32)]
wrong = CausalMeanImputation()(x[:, None].copy())[:, 0]
fixed = TimeFirstCausalMean()(x[:, None].copy())[:, 0]
reference = CausalMeanValueImputation()(x.copy())
toy_error = float(np.abs(fixed-reference).max())
assert toy_error < 1e-4
meta = pd.read_csv(ROOT / 'data/windows.csv')
rows = np.flatnonzero(meta.scope.eq('test'))
context = np.load(ROOT / 'data/windows.npz')['context'][rows]
pipe = Moirai2Predictor()
paused = np.pad(context, ((0,0),(0,8)), constant_values=np.nan)
corrected = pipe.predict(paused, 8, interface='corrected_array')
reference_path = ROOT / 'results/replication_moirai2.npz'
print('Reference keys', np.load(reference_path).files, flush=True)
cache = np.load(reference_path)
key = 'native' if 'native' in cache else '8'
assert np.array_equal(rows, cache['rows'])
full_error = float(np.abs(corrected-cache[key]).max())
assert full_error < 1e-4, full_error
complete = pipe.predict(context[:3], 16, interface='corrected_array')
unmodified = pipe.predict(context[:3], 16, interface='array')
complete_error = float(np.abs(complete-unmodified).max())
assert complete_error == 0
np.savez_compressed(ROOT / 'results/moirai2_corrected_array_test.npz', rows=rows, quantiles=corrected)
out = {'cases': len(rows), 'toy_original_tail': wrong[-8:].tolist(),
       'toy_corrected_tail': fixed[-8:].tolist(), 'toy_gluonts_max_error': toy_error,
       'full_forecast_max_error_vs_gluonts': full_error,
       'complete_input_max_error_vs_unmodified_array': complete_error,
       'implementation': 'TimeFirstCausalMean: imputer(values.T.copy()).T',
       'weights_and_observation_indicators': 'unchanged', 'passed': True}
(ROOT / 'results/moirai2_repair.json').write_text(json.dumps(out, indent=2)+'\n')
print(json.dumps(out, indent=2))
