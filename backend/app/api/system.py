from fastapi import APIRouter
from app.services.system_health import get_system_health

router = APIRouter(
    prefix="/system",
    tags=["System"]
)


@router.get("/health")
def system_health():
    return get_system_health()