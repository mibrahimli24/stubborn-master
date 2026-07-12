from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
import shutil, os
from master_app import run_production_master

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

UPLOAD_DIR = "web_storage"
os.makedirs(UPLOAD_DIR, exist_ok=True)

@app.post("/api/master")
async def master_audio(file: UploadFile = File(...)):
    raw_path = os.path.join(UPLOAD_DIR, f"raw_{file.filename}")
    master_path = os.path.join(UPLOAD_DIR, f"mastered_{file.filename}")
    with open(raw_path, "wb") as buffer: shutil.copyfileobj(file.file, buffer)
    res = run_production_master(raw_path, master_path)
    return {"orig": f"/api/download/raw_{file.filename}", "mast": f"/api/download/mastered_{file.filename}", "ratios": res["ratios"]}

@app.get("/api/download/{name}")
async def get_file(name: str): return FileResponse(os.path.join(UPLOAD_DIR, name), media_type="audio/wav")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8001)