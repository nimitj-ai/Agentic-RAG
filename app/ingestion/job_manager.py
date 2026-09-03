import uuid
import logging
from typing import Dict, Any, Optional
from enum import Enum
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

class JobStatus(str, Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class IngestionJob(BaseModel):
    job_id: str
    filename: str
    file_size: int = 0
    status: JobStatus = JobStatus.PENDING
    stage: str = "Queued in pipeline"
    progress: int = 0
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    warning: Optional[str] = None


class IngestionJobManager:
    """Manages asynchronous document ingestion background jobs with progress tracking."""

    def __init__(self):
        self.jobs: Dict[str, IngestionJob] = {}

    def create_job(self, filename: str, file_size: int = 0) -> IngestionJob:
        job_id = str(uuid.uuid4())
        job = IngestionJob(
            job_id=job_id,
            filename=filename,
            file_size=file_size,
            status=JobStatus.PENDING,
            stage="Queued in ingestion pipeline",
            progress=5,
        )
        self.jobs[job_id] = job
        return job

    def update_job_status(
        self,
        job_id: str,
        status: JobStatus,
        stage: Optional[str] = None,
        progress: Optional[int] = None,
        result: Optional[Dict[str, Any]] = None,
        error: Optional[str] = None,
        warning: Optional[str] = None,
    ):
        if job_id in self.jobs:
            job = self.jobs[job_id]
            job.status = status
            if stage:
                job.stage = stage
            if progress is not None:
                job.progress = progress
            if result is not None:
                job.result = result
            if error is not None:
                job.error = error
            if warning is not None:
                job.warning = warning

    def get_job(self, job_id: str) -> Optional[IngestionJob]:
        return self.jobs.get(job_id)


ingestion_job_manager = IngestionJobManager()

