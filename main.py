# main.py

# --- Standard Library Imports ---
import os
import json
import re
from datetime import datetime
from typing import List, Optional, Dict, Any

# --- Third-Party Imports ---
from fastapi import FastAPI, HTTPException, UploadFile, File, Form, staticfiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import ValidationError
from motor.motor_asyncio import AsyncIOMotorClient
from dotenv import load_dotenv
from bson import ObjectId

# --- Local Application Imports ---
from schemas import EmployeePayload, Metadata, Documents
from utils import serialize_doc, serialize_docs

# ----------------------------- Env & App Configuration -----------------------------
load_dotenv()

MONGODB_URI = os.getenv("MONGODB_URI", "mongodb://localhost:27017")
MONGODB_DB = os.getenv("MONGODB_DB", "mydb")
MONGODB_COLLECTION = os.getenv("MONGODB_COLLECTION", "employees")
UPLOAD_BASE_DIR = os.getenv("UPLOAD_BASE_DIR", "./uploads")

app = FastAPI(title="Employee Document Ingest API")

app.mount("/static", staticfiles.StaticFiles(directory=UPLOAD_BASE_DIR), name="static")

app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ALLOW_ORIGINS", "*").split(","),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ----------------------------- DB Lifecycle Events -----------------------------
@app.on_event("startup")
async def _startup():
    """Initializes DB connection and ensures upload directories exist."""
    os.makedirs(UPLOAD_BASE_DIR, exist_ok=True)
    app.state.client = AsyncIOMotorClient(MONGODB_URI)
    app.state.db = app.state.client[MONGODB_DB]
    
    # Initialize collections
    app.state.candidates = app.state.db["candidates"]
    app.state.candidate_documents = app.state.db["candidate_documents"]
    app.state.verifications = app.state.db["verifications"]

@app.on_event("shutdown")
async def _shutdown():
    """Closes the database connection gracefully."""
    if getattr(app.state, "client", None):
        app.state.client.close()

# ----------------------------- Health Check Endpoint -----------------------------
@app.get('/healthz')
def health_check():
    """A simple endpoint to confirm the API is running."""
    return {"status": "ok"}

# ----------------------------- API Endpoints -----------------------------

@app.post("/ingest-files")
async def ingest_files(
    metadata_json: str = Form(..., description='JSON string for metadata and file info.'),
    files: Optional[List[UploadFile]] = File(None, description="Uploaded files."),
):
    """
    Accepts candidate metadata and files, queues them for background processing,
    and returns immediately with a unique ID for status tracking.
    """
    try:
        payload_data = json.loads(metadata_json)
        metadata = Metadata(**payload_data.get("metadata", {}))
        doc_types = payload_data.get("doc_types", [])
    except (json.JSONDecodeError, ValidationError) as e:
        raise HTTPException(status_code=400, detail=f"Invalid metadata_json format: {e}")

    # 1. Insert into 'candidates' collection
    candidate_payload = {
        "metadata": metadata.model_dump(),
        "status": "QUEUED",
        "createdAt": datetime.now(),
        "updatedAt": datetime.now()
    }
    
    result = await app.state.candidates.insert_one(candidate_payload)
    candidate_id = result.inserted_id
    check_id = str(candidate_id)

    if not files:
        await app.state.candidates.update_one(
            {"_id": candidate_id},
            {"$set": {"status": "COMPLETED"}}
        )
        return {"message": "Request accepted. No files to process.", "check_id": check_id, "status": "COMPLETED"}

    pending_dir = os.path.join(UPLOAD_BASE_DIR, "pending")
    os.makedirs(pending_dir, exist_ok=True)
    
    pending_files_map = {}
    for doc_key, file in zip(doc_types, files):
        if not file.filename: continue
        safe_filename = re.sub(r'[^a-zA-Z0-9_.-]', '_', file.filename)
        pending_path = os.path.join(pending_dir, f"{check_id}_{doc_key}_{safe_filename}")
        
        with open(pending_path, "wb") as f:
            content = await file.read()
            f.write(content)
        
        pending_files_map[doc_key] = pending_path

    # 2. Insert into 'candidate_documents' collection
    documents_payload = {
        "candidate_id": candidate_id,
        "pendingFiles": pending_files_map,
        "createdAt": datetime.now(),
        "updatedAt": datetime.now()
    }
    await app.state.candidate_documents.insert_one(documents_payload)

    return {"message": "Request queued successfully.", "check_id": check_id, "status": "QUEUED"}

@app.get("/check-status/{check_id}")
async def get_check_status(check_id: str):
    """
    Retrieves the processing status and data for a specific background check.
    Aggregates data from candidates, candidate_documents, and verifications.
    """
    try:
        oid = ObjectId(check_id)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid check_id format.")
        
    # 1. Fetch Candidate Metadata
    candidate = await app.state.candidates.find_one({"_id": oid})
    if not candidate:
        raise HTTPException(status_code=404, detail="Check ID not found.")
    
    # 2. Fetch Documents
    documents = await app.state.candidate_documents.find_one({"candidate_id": oid})
    
    # 3. Fetch Verifications
    verifications = await app.state.verifications.find_one({"candidate_id": oid})
    
    # Construct the unified response (similar to old 'employees' schema)
    response = serialize_doc(candidate)
    
    if documents:
        response["documents"] = serialize_doc(documents)
        # Remove internal fields if needed
        response["documents"].pop("_id", None)
        response["documents"].pop("candidate_id", None)
    else:
        response["documents"] = {}

    if verifications:
        response["verification"] = serialize_doc(verifications)
        response["verification"].pop("_id", None)
        response["verification"].pop("candidate_id", None)
    else:
        response["verification"] = {}

    return response

@app.get("/employees")
async def get_employees(
    page: int = 1,
    limit: int = 10,
    search: Optional[str] = None
):
    """
    Retrieves a paginated and searchable list of employee records,
    formatted for the frontend candidate table.
    """
    if page < 1:
        page = 1
    if limit < 1 or limit > 100:
        limit = 10

    skip = (page - 1) * limit
    query: Dict[str, Any] = {}

    # Search by candidateName / email / employer / phone / city (optional)
    if search:
        search_regex = re.compile(search, re.IGNORECASE)
        query["$or"] = [
            {"metadata.candidateName": {"$regex": search_regex}},
            {"metadata.email": {"$regex": search_regex}},
            {"metadata.employer": {"$regex": search_regex}},
            {"metadata.phoneNumber": {"$regex": search_regex}},
            {"metadata.city": {"$regex": search_regex}},
        ]

    collection = app.state.candidates
    total_docs = await collection.count_documents(query)

    cursor = (
        collection
        .find(query)
        .sort("updatedAt", -1)
        .skip(skip)
        .limit(limit)
    )
    employees = await cursor.to_list(length=limit)

    # ---- map DB docs -> frontend-friendly "candidates" ----
    candidates = []
    for emp in employees:
        metadata = emp.get("metadata", {}) or {}

        candidates.append({
            "id": str(emp.get("_id")),
            "candidateName": metadata.get("candidateName"),
            "employer": metadata.get("employer"),
            "phoneNumber": metadata.get("phoneNumber"),
            "email": metadata.get("email"),
            "city": metadata.get("city"),
            "status": emp.get("status") or "Pending",
        })

    # ---- final response ----
    return {
        "candidates": candidates,
        "pagination": {
            "currentPage": page,
            "totalPages": (total_docs + limit - 1) // limit,
            "totalEntries": total_docs,
        },
    }

# ---------------- LIST ALL CANDIDATES (Deprecated/Duplicate, removing or aliasing) ----------------
@app.get("/candidates")
async def list_candidates(page: int = 1, limit: int = 10):
    return await get_employees(page, limit)
