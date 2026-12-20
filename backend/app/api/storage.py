"""
Storage endpoints for serving media files locally.
In production, this would be replaced by direct S3/CDN access or signed URLs.
"""
from fastapi import APIRouter, HTTPException, status, Depends
from fastapi.responses import FileResponse
from app.services.storage import storage_service
from app.api.dependencies import get_current_user
from app.models.user import User
from app.models.base import get_db
from app.models.claim import Claim
from app.models.enums import UserRole
from sqlalchemy.orm import Session

router = APIRouter()


def _authorize_claim_file_access(current_user: User, claim: Claim) -> None:
    role = getattr(current_user.role, "value", current_user.role)
    allowed_roles = {UserRole.CUSTOMER.value, UserRole.SURVEYOR.value, UserRole.ADMIN.value}
    if role not in allowed_roles:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Role cannot access claim media")
    if role == UserRole.CUSTOMER.value and claim.customer_id != str(current_user.id):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="You can only access your own claim media")

@router.get("/{folder}/{claim_id}/{filename}")
async def get_file(
    folder: str,
    claim_id: str,
    filename: str,
    # 🛡️ Sentinel: Security fix - Require authentication for sensitive file downloads
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Serve a file from storage.
    """
    claim = db.query(Claim).filter(Claim.id == claim_id).first()
    if claim is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Claim not found")
    _authorize_claim_file_access(current_user, claim)

    # Construct object key only after authorizing the claim.
    object_key = f"{folder}/{claim_id}/{filename}"
    
    # Check if file exists
    file_path = storage_service.download_file(object_key)
    
    if not file_path:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="File not found"
        )
    
    return FileResponse(file_path)
