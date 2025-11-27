import os
import asyncio
import imaplib
import email
import re
from email.header import decode_header
from datetime import datetime, timezone
from motor.motor_asyncio import AsyncIOMotorClient
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

GMAIL_USER = os.getenv("GMAIL_USER")
GMAIL_APP_PASSWORD = os.getenv("GMAIL_APP_PASSWORD")
MONGODB_URI = os.getenv("MONGODB_URI", "mongodb://localhost:27017")
MONGODB_DB = os.getenv("MONGODB_DB", "mydb")
AZURE_PROFILE = "4O"

# ... imports ...
from azure_client import get_azure_client, get_azure_deployment
from llm_parser import compare_verification_details, parse_email_reply

def clean_text(text):
    if not text:
        return None
    return text.strip()

def parse_email_body(body):
    """
    Parses the email body to extract verification details (fallback regex).
    """
    if not body:
        return {}

    body_lines = body.splitlines()
    cleaned_lines = []
    for line in body_lines:
        if re.match(r"On\s.*wrote:", line) or line.strip().startswith(">") or line.strip() == "-----Original Message-----":
            break
        cleaned_lines.append(line)
    
    cleaned_body = "\n".join(cleaned_lines)
    
    details = {}
    patterns = {
        "employmentPeriod": r"Employment period[^:\n]*[:\-]\s*([^\n]*)",
        "designation": r"Designation[^:\n]*[:\-]\s*([^\n]*)",
        "lastDrawnCtc": r"Last drawn CTC[^:\n]*[:\-]\s*([^\n]*)",
        "conductIssues": r"Any performance or conduct issues[^:\n]*[:\-]\s*([^\n]*)"
    }

    for key, pattern in patterns.items():
        match = re.search(pattern, cleaned_body, re.IGNORECASE)
        if match:
            details[key] = clean_text(match.group(1))
    
    return details

async def process_emails():
    """
    Connects to Gmail, fetches unread emails, parses them,
    and updates the database with verification details.
    """
    print("Connecting to Gmail...")
    try:
        mail = imaplib.IMAP4_SSL("imap.gmail.com")
        mail.login(GMAIL_USER, GMAIL_APP_PASSWORD)
        mail.select("inbox")
    except Exception as e:
        print(f"Failed to connect to Gmail: {e}")
        return

    # Search for unread emails with specific subject
    # We only want replies to our verification emails
    status, messages = mail.search(None, '(UNSEEN SUBJECT "Employment verification for")')
    if status != "OK":
        print("No messages found or error in search.")
        return

    email_ids = messages[0].split()
    print(f"Found {len(email_ids)} unread emails.")

    # Connect to MongoDB
    client = AsyncIOMotorClient(MONGODB_URI)
    db = client[MONGODB_DB]
    candidates_col = db["candidates"]
    verifications_col = db["verifications"]
    documents_col = db["candidate_documents"]

    # Initialize Azure Client
    try:
        azure_client = get_azure_client(AZURE_PROFILE)
        deployment_name = get_azure_deployment(AZURE_PROFILE)
    except Exception as e:
        print(f"Azure config error: {e}")
        azure_client = None

    for email_id in email_ids:
        try:
            # Fetch the email
            res, msg_data = mail.fetch(email_id, "(RFC822)")
            for response_part in msg_data:
                if isinstance(response_part, tuple):
                    msg = email.message_from_bytes(response_part[1])
                    subject = decode_header(msg["Subject"])[0][0]
                    if isinstance(subject, bytes):
                        subject = subject.decode()
                    
                    sender = msg.get("From")
                    print(f"Processing email from: {sender}, Subject: {subject}")

                    # Extract sender email address
                    sender_email_match = re.search(r"<(.+?)>", sender)
                    sender_email = sender_email_match.group(1) if sender_email_match else sender

                    # Find the candidate associated with this previous HR email
                    # We check 'metadata.previousHrEmail' in candidates collection
                    candidate = await candidates_col.find_one(
                        {"metadata.previousHrEmail": sender_email}
                    )

                    if not candidate:
                        print(f"No candidate found for HR email: {sender_email}")
                        continue
                    
                    print(f"Found candidate: {candidate.get('metadata', {}).get('candidateName')}")

                    # Extract body
                    body = ""
                    if msg.is_multipart():
                        for part in msg.walk():
                            content_type = part.get_content_type()
                            content_disposition = str(part.get("Content-Disposition"))
                            if content_type == "text/plain" and "attachment" not in content_disposition:
                                body = part.get_payload(decode=True).decode()
                                break
                    else:
                        body = msg.get_payload(decode=True).decode()

                    # Parse details using LLM
                    if azure_client:
                        extracted_details = parse_email_reply(azure_client, deployment_name, body)
                    else:
                        print("Azure client not available. Falling back to regex (or skipping).")
                        extracted_details = parse_email_body(body)

                    print(f"Extracted Details: {extracted_details}")

                    if not extracted_details:
                        print("Could not extract details. Skipping update.")
                        continue

                    # --- Cross-Check with Relieving Letter ---
                    cross_check_result = {}
                    if azure_client:
                        # Fetch relieving letter data from candidate_documents
                        doc_record = await documents_col.find_one({"candidate_id": candidate["_id"]})
                        relieving_data = {}
                        
                        if doc_record and "rawVisionOutput" in doc_record:
                             relieving_data = doc_record["rawVisionOutput"].get("relievingLetter", {}).get("extracted", {})
                        
                        if relieving_data:
                            print("Performing cross-check with Relieving Letter...")
                            cross_check_result = compare_verification_details(
                                azure_client, deployment_name, relieving_data, extracted_details
                            )
                            print(f"Cross-check result: {cross_check_result.get('match_status')}")
                        else:
                            print("No relieving letter data found for cross-check.")

                    # Update Verifications Collection
                    update_payload = {
                        "previousHrReplyDetails": extracted_details,
                        "previousHrReplyReceivedAt": datetime.now(timezone.utc),
                        "previousHrEmailRecieved": True,
                        "crossCheckResult": cross_check_result
                    }
                    
                    await verifications_col.update_one(
                        {"candidate_id": candidate["_id"]},
                        {"$set": update_payload},
                        upsert=True
                    )
                    
                    # Mark email as read (optional, already done by fetch but good practice)
                    # mail.store(email_id, '+FLAGS', '\\Seen')

        except Exception as e:
            print(f"Error processing email {email_id}: {e}")

    mail.close()
    mail.logout()
    print("Email processing finished.")

if __name__ == "__main__":
    asyncio.run(process_emails())
