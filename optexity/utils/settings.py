import logging
from typing import Literal

from pydantic import AliasChoices, Field, model_validator

from optexity.utils.llm_settings import LLMSettings

logger = logging.getLogger(__name__)


class Settings(LLMSettings):
    SERVER_URL: str = "https://api.optexity.com"
    HEALTH_ENDPOINT: str = "api/v1/health"
    INFERENCE_ENDPOINT: str = "api/v1/inference"
    ADD_EXAMPLE_ENDPOINT: str = "api/v1/add_example"
    UPDATE_EXAMPLE_ENDPOINT: str = "api/v1/update_example"
    START_TASK_ENDPOINT: str = "api/v1/start_task"
    COMPLETE_TASK_ENDPOINT: str = "api/v1/complete_task"
    # How long a worker keeps retrying a bridge callback after a connection
    # error or 5xx. Covers a bridge restart. 4xx is not retried.
    # initiate_callback is the exception: one attempt, so a lost response
    # cannot send the customer webhook twice.
    SERVER_CALLBACK_RETRY_SECONDS: float = 30.0
    SAVE_OUTPUT_DATA_ENDPOINT: str = "api/v1/save_output_data"
    REQUEST_DOWNLOAD_UPLOAD_URLS_ENDPOINT: str = "api/v1/request_download_upload_urls"
    CONFIRM_DOWNLOADS_ENDPOINT: str = "api/v1/confirm_downloads"
    SAVE_TRAJECTORY_ENDPOINT: str = "api/v1/save_trajectory"
    INITIATE_CALLBACK_ENDPOINT: str = "api/v1/initiate_callback"
    GET_CALLBACK_DATA_ENDPOINT: str = "api/v1/get_callback_data"
    FETCH_EMAIL_MESSAGES_ENDPOINT: str = "api/v1/fetch_email_messages"
    FETCH_SLACK_MESSAGES_ENDPOINT: str = "api/v1/fetch_slack_messages"
    FETCH_SMS_MESSAGES_ENDPOINT: str = "api/v1/fetch_sms_messages"
    INTEGRATION_SECRETS_ENDPOINT: str = "api/v1/integration-secrets/{type}/encrypt"
    HUMAN_IN_LOOP_ENDPOINT: str = "api/v1/human_in_loop"
    FRONTEND_URL: str = "https://app.optexity.com"

    FERNET_SECRET_KEY: str | None = None  # required when using integration secrets
    SERVICE_KEY: str | None = None

    OPTEXITY_API_KEY: str = Field(
        validation_alias=AliasChoices("OPTEXITY_API_KEY", "API_KEY")
    )

    CHILD_PORT_OFFSET: int = 9000
    WEBSOCKIFY_PORT: int = 8080
    DEPLOYMENT: Literal["dev", "prod"]
    LOCAL_CALLBACK_URL: str | None = None

    USE_PLAYWRIGHT_BROWSER: bool = True
    # Lite worker: after each task, run a full GC and ask glibc to return
    # freed heap pages to the OS (malloc_trim), so one big task does not keep
    # the long-lived worker's memory high for the rest of its life.
    LITE_FREE_MEMORY_AFTER_TASK: bool = True

    PROXY_URL: str | None = None
    PROXY_USERNAME: str | None = None
    PROXY_PASSWORD: str | None = None
    PROXY_COUNTRY: str | None = None
    # Single provider or comma-separated list aligned with PROXY_URL
    # (e.g. "oxylabs,brightdata,other"). Parsed by ``proxy_config``.
    PROXY_PROVIDER: str | None = None

    BROWSER_USE_API_KEY: str | None = None

    DOWNLOAD_TIMEOUT_SECONDS: float = 200.0

    # Refuse /allocate_task (503) when cgroup used/total exceeds this so opcloud
    # retires the worker and requeues the task elsewhere.
    ALLOCATE_MEMORY_REFUSE_THRESHOLD: float = 0.75

    UPLOAD_CONNECT_TIMEOUT_SECONDS: float = 30.0
    UPLOAD_WRITE_TIMEOUT_SECONDS: float = 300.0
    UPLOAD_READ_TIMEOUT_SECONDS: float = 600.0
    UPLOAD_POOL_TIMEOUT_SECONDS: float = 30.0

    @model_validator(mode="after")
    def validate_local_callback_url(self):
        if self.DEPLOYMENT == "prod" and self.LOCAL_CALLBACK_URL is not None:
            raise ValueError("LOCAL_CALLBACK_URL is not allowed in prod mode")

        providers = [
            p.strip() for p in (self.PROXY_PROVIDER or "").split(",") if p.strip()
        ]
        if "oxylabs" in providers and self.PROXY_COUNTRY is None:
            self.PROXY_COUNTRY = "US"
        return self

    # Config (env_file / extra) is inherited from LLMSettings.


settings = Settings()  # pyright: ignore[reportCallIssue]
