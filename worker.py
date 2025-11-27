# worker.py

import os
import asyncio
import json
import re
from datetime import datetime, timezone
from motor.motor_asyncio import AsyncIOMotorClient
from dotenv import load_dotenv
from bson import ObjectId

# --- Local Application Imports ---
from azure_client import get_azure_client, get_azure_deployment
from llm_parser import parse_single_doc_with_vision, check_document_consistency
from utils import save_local_payload, merge_vision_into_structured
from email_utils import send_email

# ----------------------------- Worker Configuration -----------------------------
load_dotenv()
MONGODB_URI = os.getenv("MONGODB_URI", "mongodb://localhost:27017")
MONGODB_DB = os.getenv("MONGODB_DB", "mydb")
AZURE_PROFILE = "4O"

# ----------------------------- Core Worker Logic -----------------------------
async def process_single_job(db, job):
    check_id_str = str(job["_id"])
    print(f"[{check_id_str}] Found job. Locking and processing...")

    candidates_col = db["candidates"]
    documents_col = db["candidate_documents"]
    verifications_col = db["verifications"]

    await candidates_col.update_one(
        {"_id": job["_id"]},
        {"$set": {"status": "PROCESSING", "updatedAt": datetime.now(timezone.utc)}}
    )

    try:
        client = get_azure_client(AZURE_PROFILE)
        deployment = get_azure_deployment(AZURE_PROFILE)
    except Exception as e:
        print(f"[{check_id_str}] Azure config error: {e}")
        await candidates_col.update_one(
            {"_id": job["_id"]},
            {"$set": {"status": "FAILED", "error_message": str(e)}}
        )
        return

    # Fetch pending files from candidate_documents
    doc_record = await documents_col.find_one({"candidate_id": job["_id"]})
    pending_files = doc_record.get("pendingFiles", {}) if doc_record else {}

    if not pending_files:
        print(f"[{check_id_str}] No pending files found. Marking as complete.")
        await candidates_col.update_one(
            {"_id": job["_id"]},
            {"$set": {"status": "COMPLETED"}}
        )
        return

    vision_results = {}
    saved_file_infos = {}

    for doc_key, pending_path in pending_files.items():
        try:
            filename = os.path.basename(pending_path).split("_", 2)[-1]
            with open(pending_path, "rb") as f:
                content = f.read()

            parsed = parse_single_doc_with_vision(
                client, deployment, content, filename=filename, doc_key=doc_key,
            )
            vision_results[doc_key] = parsed or {}
            permanent_path = save_local_payload(doc_key, filename, content, parsed or {})

            # Check validation status
            is_valid = parsed.get("is_valid_type", True) # Default to True if not present
            validation_reason = parsed.get("validation_reason")
            status = "VERIFIED" if is_valid else "REUPLOAD_NEEDED"

            if doc_key not in saved_file_infos:
                saved_file_infos[doc_key] = []
            
            file_info = {
                "fileName": filename, 
                "filePath": permanent_path,
                "status": status
            }
            if not is_valid:
                file_info["validationError"] = validation_reason

            saved_file_infos[doc_key].append(file_info)
            os.remove(pending_path)
        except Exception as e:
            print(f"[{check_id_str}] Failed to process file {pending_path}: {e}")
            continue

    # Update candidate_documents with parsed results
    update_payload = {}
    for doc_key, file_infos in saved_file_infos.items():
        # Store file info
        update_payload[f"documents.{doc_key}"] = file_infos
        # Store raw vision output if needed (optional, but good for debugging)
        if doc_key in vision_results:
             update_payload[f"rawVisionOutput.{doc_key}"] = vision_results[doc_key]

    # Clear pending files
    update_payload["pendingFiles"] = {}
    update_payload["updatedAt"] = datetime.now(timezone.utc)

    await documents_col.update_one(
        {"candidate_id": job["_id"]},
        {"$set": update_payload}
    )

    # --- Cross-Document Consistency Check ---
    # Aggregate all extracted data
    all_extracted = {}
    for k, v in vision_results.items():
        if v.get("extracted"):
            all_extracted[k] = v["extracted"]
    
    # Add existing (if any) - logic simplified for now as we just processed everything
    
    consistency_result = {}
    if all_extracted:
        print(f"[{check_id_str}] Performing cross-document consistency check...")
        consistency_result = check_document_consistency(client, deployment, all_extracted)
        print(f"[{check_id_str}] Consistency check result: {consistency_result.get('status')}")

    # Update Verifications Collection
    verification_payload = {
        "candidate_id": job["_id"],
        "consistencyCheck": consistency_result,
        "updatedAt": datetime.now(timezone.utc)
    }
    
    # Upsert into verifications
    await verifications_col.update_one(
        {"candidate_id": job["_id"]},
        {"$set": verification_payload},
        upsert=True
    )

    # Mark Candidate as COMPLETED
    await candidates_col.update_one(
        {"_id": job["_id"]},
        {"$set": {"status": "COMPLETED", "updatedAt": datetime.now(timezone.utc)}}
    )
    print(f"[{check_id_str}] Job finished successfully.")

    # 6. Send verification email to previous HR (if email present)
    metadata = job.get("metadata", {}) or {}
    previous_hr_email = metadata.get("previousHrEmail")
    
    print(f"[{check_id_str}] Checking for previous HR email. Found: {previous_hr_email}")

    if previous_hr_email:
        print(f"[{check_id_str}] Previous HR email found: {previous_hr_email}. Attempting to send...")
        candidate_name = metadata.get("candidateName") or "the candidate"
        employer = metadata.get("employer") or "your ex-employee"

        # Try to get details from relieving letter
        relieving_data = {}
        if "relievingLetter" in vision_results:
            relieving_data = vision_results["relievingLetter"].get("extracted", {})

        # Extract specific fields
        claimed_position = relieving_data.get("position") or relieving_data.get("Designation") or "Not specified"
        claimed_salary = relieving_data.get("salary_details") or relieving_data.get("salary") or "Not specified"
        claimed_joining = relieving_data.get("joining_date") or "Not specified"
        claimed_relieving = relieving_data.get("relieving_date") or "Not specified"

        subject = f"Employment verification for {candidate_name}"
        
        # Construct body
        if relieving_data:
             body = f"""Dear Sir/Madam,

        We are conducting a background verification for {candidate_name}, who has mentioned
        previous employment at your organization ({employer}).

        The candidate has provided the following details:
        - Designation: {claimed_position}
        - Employment Period: {claimed_joining} to {claimed_relieving}
        - Last Drawn Salary: {claimed_salary}

        Kindly confirm if these details match your records.
        
        Also, please confirm:
        - Any performance or conduct issues (if applicable)

        You may reply directly to this email with your confirmation.

        Thanks and regards,
        Background Verification Team
        """
        else:
            body = f"""Dear Sir/Madam,

            We are conducting a background verification for {candidate_name}, who has mentioned
            previous employment at your organization ({employer}).

            Kindly confirm the following details at your convenience:
            - Employment period
            - Designation
            - Last drawn CTC (optional)
            - Any performance or conduct issues (if applicable)

            You may reply directly to this email with your confirmation.

            Thanks and regards,
            Background Verification Team
            """

        try:
            await asyncio.to_thread(
                send_email,
                previous_hr_email,
                subject,
                body,
            )

            await verifications_col.update_one(
                {"candidate_id": job["_id"]},
                {
                    "$set": {
                        "previousHrEmailSent": True,
                        "previousHrEmailSentAt": datetime.now(timezone.utc),
                        "previousHrEmailRecieved": False,
                    }
                },
                upsert=True
            )
            print(f"[{check_id_str}] Verification email sent to {previous_hr_email}")
        except Exception as e:
            await verifications_col.update_one(
                {"candidate_id": job["_id"]},
                {
                    "$set": {
                        "previousHrEmailSent": False,
                        "previousHrEmailError": str(e),
                        "previousHrEmailSentAt": datetime.now(timezone.utc),
                    }
                },
                upsert=True
            )
            print(f"[{check_id_str}] Failed to send verification email: {e}")
    else:
        print(f"[{check_id_str}] No previous HR email provided. Skipping verification email.")


async def main():
    """The main function for the worker process."""
    print("Worker starting...")
    client = AsyncIOMotorClient(MONGODB_URI)
    db = client[MONGODB_DB]
    
    # Look for queued jobs in 'candidates' collection
    candidates_col = db["candidates"]
    job = await candidates_col.find_one({"status": "QUEUED"})
    
    if job:
        await process_single_job(db, job)
    else:
        print("No queued jobs found.")
    client.close()
    print("Worker finished.")

# ----------------------------- Script Entry Point -----------------------------
if __name__ == "__main__":
    asyncio.run(main())