# TimesFM checkpoint recovery (2026-12-01)

The recovered checkpoint is a **candidate, not proven historical provenance**.
The machine-readable [manifest](checkpoint_evidence.json) inventories existing local files;
no weights were downloaded and no forecasts or frozen results were regenerated.

| Evidence | What it establishes | What it cannot establish |
|---|---|---|
| Local HF snapshot `1d952420fba87f3c6dee4f240de0f1a0fbc790e3` | Existing candidate config/weight bytes and SHA256 values | That the historical process loaded them |
| Present API revision and weight LFS SHA256 | Current upstream identity and byte comparison | Historical resolution of a mutable model name |
| Local creation/modification times (UTC) | Filesystem metadata observed now | Authenticated download, inference or run times |
| Forecast SHA256 and committed-blob SHA256 | Identity of the frozen forecast artifact | Which checkpoint produced it or its training corpus |

The candidate files have local timestamps on 2026-11-21, consistent with availability before
the forecast cache's recorded Git change (`6b24b22`, 2026-11-21 17:44:22 +05:30).
The current checkout's forecast file has 2026-11-22 filesystem times, illustrating that
copy/checkout times differ from run times. Git dates are recorded metadata too, not authenticated timing.
No contemporaneous run manifest binds the candidate revision/weight hashes to these predictions.
Pretraining overlap and input-vintage independence remain unresolved.

## Prospective loads

`TimesFMForecaster` now passes the full candidate SHA via `revision=`. Overrides must be full
40-character lowercase commit SHAs; missing pinned weights raise rather than falling back to `main`.
The pin applies to new model loads, including `forecast_tsfm.py` and forward cache extensions.
Already cached rows retain unresolved historical provenance. This is not a new backtest or proof of
training-data exclusion. The signal still uses context through close t; pinning does not repair
the historical cleaning or execution assumptions.

Checked against installed `timesfm==3.0.2`, `huggingface_hub==0.30.2`, `torch==2.8.0+cu128`:

- Public `from_pretrained(pretrained_model_name_or_path, *, ..., revision=None, **model_kwargs)`
  accepts `revision` as a keyword, not as a constructor/model configuration field.
- Installed `timesfm/timesfm_2p5/timesfm_2p5_torch.py::_from_pretrained` forwards it to
  `hf_hub_download` for both `config.json` and `model.safetensors`.
- [Official API reference](https://github.com/google-research/timesfm/blob/master/timesfm-forecasting/references/api_reference.md)
  also lists revision support; defaults in newer documentation can differ from the installed version.
- Mock loader tests require that exact keyword and cover CPU setup and failure without fallback.

## Recheck without inference

```powershell
.venv/Scripts/python.exe scripts/v3/checkpoint_evidence.py --output checkpoint_evidence-new.json
.venv/Scripts/python.exe -m pytest tests/test_tsfm_revision.py tests/test_checkpoint_evidence.py -q
```

The collector needs the existing HF cache and network access to the API, but does not import TimesFM
or torch. `--hf-cache` overrides the cache root. A supplied output must be new; compare a later inventory
with the committed one rather than replacing historical observations. Keep recording revision, actual
weight hashes, input hashes, environment and output hashes together for future runs. That missing
contemporaneous linkage cannot be manufactured by hashing files today.
