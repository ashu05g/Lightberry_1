import os

import aioboto3
from pydantic import BaseModel, Field

from brains_server.platforms.gcp import GcpSecretAccessor


class AwsConfig(BaseModel):
    """Configuration for AWS."""

    #: API key for AWS
    aws_access_key_id: str | None = Field(default_factory=lambda: os.getenv("AWS_ACCESS_KEY_ID", None))
    #: Secret access key for AWS
    aws_secret_access_key: str | None = Field(default_factory=lambda: os.getenv("AWS_SECRET_ACCESS_KEY", None))
    #: Session token for AWS
    aws_session_token: str | None = Field(default_factory=lambda: os.getenv("AWS_SESSION_TOKEN", None))
    #: AWS region name
    region_name: str | None = Field(default_factory=lambda: os.getenv("AWS_REGION", None))
    #: AWS profile name
    profile_name: str | None = Field(default_factory=lambda: os.getenv("AWS_PROFILE_NAME", None))
    #: AWS account ID
    aws_account_id: str | None = Field(default_factory=lambda: os.getenv("AWS_ACCOUNT_ID", None))

    @classmethod
    async def create(cls, region_name: str = "us-west-2") -> AwsConfig:
        """Create an AwsConfig from environment variables.

        Returns:
            An initialized AwsConfig.
        """
        return cls(
            aws_access_key_id=await GcpSecretAccessor.get_secret("aws-access-key-id", "AWS_ACCESS_KEY_ID"),
            aws_secret_access_key=await GcpSecretAccessor.get_secret("aws-secret-access-key", "AWS_SECRET_ACCESS_KEY"),
            region_name=region_name,
        )

    def create_session(self) -> aioboto3.Session:
        """Create an aioboto3 session using the configuration.

        Returns:
            An aioboto3 Session object.
        """
        return aioboto3.Session(
            aws_access_key_id=self.aws_access_key_id,
            aws_secret_access_key=self.aws_secret_access_key,
            aws_session_token=self.aws_session_token,
            region_name=self.region_name,
            profile_name=self.profile_name,
        )
