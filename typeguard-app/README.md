# TypeGuard local demo

```powershell
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
uvicorn main:app
```

Optional: put `final_transformer.pt` and `scaling.npz` (saved by notebook 08) in `model/`.
Open http://127.0.0.1:8000. A research demo: never use a real password.
