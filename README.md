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
    python -m venv venv
    venv\Scripts\Activate.ps1        # Windows PowerShell
    # source venv/bin/activate          # macOS/Linux
    python -m pip install --upgrade pip
    python -m pip install -r requirements-dev.txt

### React frontend
    npm create vite@latest frontend -- --template react
    cd frontend
    npm install
    npm run dev

### API
    uvicorn api.main:app --reload

## Data
See data/raw/README.md. Datasets: GenImage (non-commercial license), CIFAKE (MIT).
