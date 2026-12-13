# Contributing

1. **Preserve sealed test isolation:** Never evaluate, tune, or select hyperparameters or thresholds using the Bihar (`IN-BR`) final test set (`artifacts/spatial_v2/`).
2. **Never fabricate georeferencing or legal thresholds:**
   - Do not synthesize raster affine transforms from rounded SentinelKilnDB filenames.
   - Any siting threshold added to `configs/rules/` must cite an official dated notification and jurisdiction.
   - Every flagged compliance output must state **`potential violation, needs field verification`**.
3. **Verify before committing:**
   ```powershell
   .\.venv\Scripts\python.exe -m unittest discover -s tests -v
   ```
4. **Never commit large binaries, secrets, or raw datasets:** Keep `data/`, `*.pt`, `*.tif`, `*.zip`, and `.venv/` ignored.
