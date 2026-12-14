# AI Image Detector Frontend

React and Vite frontend for uploading an image and displaying the FastAPI
prediction result.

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

## API URL

The frontend reads `VITE_API_URL`.

- Local development: `.env.example` uses `http://localhost:8000`.
- Production: set `VITE_API_URL` to the deployed FastAPI URL before building.

Example:

```env
VITE_API_URL=https://your-api-host
```

## Commands

```powershell
npm.cmd run dev
npm.cmd run build
npm.cmd run lint
npm.cmd run preview
```

The frontend accepts JPG, PNG, and WEBP files up to 5 MB. It sends the selected
file to `POST /predict` and displays the returned `fake_probability`, model
name, and optional Grad-CAM image.
