# AI-Generated vs Real Image Detector

CNN-based detector for AI-generated images, with a React frontend (Vercel) and a Python model/API.

## Workflow map
| Steps | Where |
|---|---|
| 1-3 Problem, data, understanding | notebooks/01 |
| 4 Audit and cleaning | notebooks/02, src/audit.py |
| 5 EDA | notebooks/03, src/eda.py |
| 6 Splitting | notebooks/04, src/split.py |
| 7-8 Preprocessing, augmentation | notebooks/05, src/transforms.py |
| 9 Baseline | notebooks/06, src/baseline.py |
| 10 CNN from scratch | notebooks/07, src/cnn.py |
| 11 Transfer learning | notebooks/08, src/transfer.py |
| 12 Tuning | notebooks/09, src/tune.py |
| 13 Evaluation | notebooks/10, src/evaluate.py |
| 14 Error analysis | notebooks/11, src/error_analysis.py, src/gradcam.py |
| 15-16 Selection, packaging | notebooks/12, src/select_final.py, src/package_model.py |
| 17 Application | frontend/ + api/ |
| 18 Deployment | Vercel (frontend) + separate API host |
| 19 GitHub docs | this README |
| 20-21 Report, manual | reports/ |
| 22 Demo | docs/demo_script.md |

## Setup
### Python
```powershell
python -m venv venv
venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
```

### React frontend
```powershell
cd frontend
npm install
npm.cmd run dev
```

### API
```powershell
.\venv\Scripts\python.exe -m uvicorn api.main:app --reload
```

### Start backend and frontend together
From Windows PowerShell in this project folder, run:

    .\start_all.bat

This opens the backend and frontend in separate terminals:

- Backend: `http://localhost:8000`
- Frontend: `http://localhost:5173`

The API uses the committed runtime model at
`data/interim/pipeline/model.onnx` with
`data/interim/pipeline/model_config.json`.

If those files are absent, the API can extract them from
`data/interim/pipeline/model_package.zip` when `MODEL_PACKAGE` points to that
package. To generate a package through the complete Python pipeline:

    python run_pipeline.py --start audit --stop package_model

For a separate frontend/API deployment, set:

- `VITE_API_URL` in the frontend to the public API URL
- `CORS_ORIGINS` in the API to the frontend origin
- `MODEL_PACKAGE` in the API to an alternate model package path, if needed

## Validation

Run the project checks before committing:

```powershell
.\venv\Scripts\python.exe -m pytest -q
cd frontend
npm.cmd run lint
npm.cmd run build
```

## Data
See `data/raw/README.md` for dataset locations and handling.

The project uses CIFAKE for development, model training, validation, and its official held-out test split. Tiny-GenImage is streamed from Hugging Face as a separate external evaluation set; its generator labels support generator-level reporting. Select models and thresholds on CIFAKE validation only, then evaluate on CIFAKE test and Tiny-GenImage validation without tuning on the latter. The Hugging Face dataset has no official test split, so report its validation results as an external evaluation rather than a test-set result.

## Run the Python pipeline
From this directory, activate the virtual environment and run:

    python run_pipeline.py --start audit --stop split

The start/stop options use the stage names listed in `src/pipeline.py`. Later stages train models, tune settings, and stream Tiny-GenImage during external evaluation, so those steps take longer and need an internet connection.
