from app.infrastructure.storage.local_storage import LocalStorage
import os
from pathlib import Path

class FileUploadService:
    def __init__(self, storage: LocalStorage = None):
        self.storage = storage

    def upload(self, file) -> dict:

        document_id, path = self.storage.save_file(file)
        absolute_path = str(path.resolve()) if isinstance(path, Path) else os.path.abspath(path)
        filename = Path(path).name if isinstance(path, Path) else os.path.basename(path)
        return {
            "document_id": document_id,
            "filename": filename,
            "file_path": absolute_path,
            "message": "File uploaded successfully."
        }

    def delete_file(self, file_path: str) -> None:
        self.storage.delete_file(file_path)