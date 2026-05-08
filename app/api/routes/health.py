from fastapi import APIRouter, Depends
from app.core.config import Settings, get_settings
from app.models.schemas import HealthResponse
from app.services.transcription_service import TranscriptionService

router = APIRouter(tags=["health"])


def get_transcription_service() -> TranscriptionService:  # pragma: no cover
    from app.main import transcription_service
    return transcription_service


@router.get("/health", response_model=HealthResponse)
async def health(
    settings: Settings = Depends(get_settings),
    service: TranscriptionService = Depends(get_transcription_service),
):
    return HealthResponse(
        status="ok",
        version=settings.app_version,
        model_loaded=service.is_ready,
        device=service.device,
    )
