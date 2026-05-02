"""Disabled face registration service."""

import dataclasses

from brains_server.brains.message_types import TimestampedImage
from brains_server.external_services.aws import AwsConfig


@dataclasses.dataclass
class FaceRegistrationResult:
    """Structured result of a face registration attempt."""

    success: bool
    message: str
    rekognition_face_id: str | None = None


@dataclasses.dataclass
class FaceRegistrationConfig:
    """Configuration for face registration service construction."""

    aws_config: AwsConfig
    rekognition_collection_id: str
    organization_id: str | None
    character_id: str


class FaceRegistrationService:
    """Disabled face registration service."""

    def __init__(
        self,
        aws_config: AwsConfig,
        rekognition_collection_id: str,
        organization_id: str | None,
        character_id: str,
    ) -> None:
        del aws_config, rekognition_collection_id, organization_id, character_id

    @classmethod
    def from_config(cls, config: FaceRegistrationConfig) -> FaceRegistrationService:
        """Create a service instance from configuration."""
        return cls(
            aws_config=config.aws_config,
            rekognition_collection_id=config.rekognition_collection_id,
            organization_id=config.organization_id,
            character_id=config.character_id,
        )

    async def register(
        self,
        name: str,
        role: str,
        description: str,
        image: TimestampedImage | None,
    ) -> FaceRegistrationResult:
        """Return a disabled response for face registration requests."""
        del name, role, description, image
        return FaceRegistrationResult(
            success=False,
            message="Face registration is currently disabled.",
        )
