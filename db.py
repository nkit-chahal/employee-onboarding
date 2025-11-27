# db.py
from datetime import datetime, timezone
from typing import Dict, Any, Optional
from motor.motor_asyncio import AsyncIOMotorClient
from schemas import EmployeePayload

COLLECTION = "employees"

async def get_db_client() -> AsyncIOMotorClient:
    """
    Placeholder for dependency injection of the DB client.
    In a real app, you might manage this differently (e.g., in `main.py` state).
    """
    # This is a simplified approach. In main.py, we'll attach the client to the app state.
    pass

async def upsert_employee(db_collection, employee: EmployeePayload) -> Dict[str, Any]:
    """
    Inserts or updates an employee record in the database based on email.
    """
    now = datetime.now(timezone.utc)
    body = employee.model_dump(exclude_unset=True) # Don't save empty optional fields

    if employee.metadata.email:
        filter_ = {"metadata.email": employee.metadata.email}
        update = {"$set": {**body, "updatedAt": now}, "$setOnInsert": {"createdAt": now}}
        result = await db_collection.update_one(filter_, update, upsert=True)
        if result.upserted_id:
            oid = result.upserted_id
            action = "inserted"
        else:
            doc = await db_collection.find_one(filter_, {"_id": 1})
            oid = doc["_id"]
            action = "updated"
        return {"status": "ok", "action": action, "id": str(oid)}
    else:
        # If no email is provided, always insert a new document
        body["createdAt"] = now
        body["updatedAt"] = now
        result = await db_collection.insert_one(body)
        return {"status": "ok", "action": "inserted", "id": str(result.inserted_id)}