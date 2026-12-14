# AI Image Detector Frontend

React and Vite frontend for uploading an image and running the ResNet18 ONNX
model directly in the browser.

## Install and run

From the project root:

```powershell
cd frontend
npm install
npm.cmd run dev
```

The development server normally starts at `http://localhost:5173`.

To start the backend and frontend together from the project root, use:

```powershell
.\start_all.bat
```

## Browser model

The static build reads:

- `public/models/model.onnx`
- `public/models/model_config.json`
- ONNX Runtime WASM and MJS files in `public/models`

The browser performs preprocessing and ONNX inference without a backend server.
The FastAPI API remains available for local/backend deployment.

## Commands

```powershell
npm.cmd run dev
npm.cmd run build
npm.cmd run lint
npm.cmd run preview
```

The frontend accepts JPG, PNG, and WEBP files up to 5 MB. It displays the
browser-generated `fake_probability` and model name.
