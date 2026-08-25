import uuid
from datetime import datetime
from pydantic import BaseModel, ConfigDict


class DocumentResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    filename: str
    file_type: str
    page_count: int
    file_size_bytes: int
    status: str
    created_at: datetime


class DocumentDetailResponse(DocumentResponse):
    chunk_count: int


class UploadResponse(BaseModel):
    message: str
    document_id: uuid.UUID
    filename: str
    chunks_created: int