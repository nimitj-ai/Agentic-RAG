from pathlib import Path
import shutil
from uuid import uuid4

Uploads_DIR = Path(__file__).parent.parent.parent / "uploads"
Uploads_DIR.mkdir(exist_ok=True)


class LocalStorage:
    def __init__(self, storage_dir: Path = Uploads_DIR):
        self.storage_dir = storage_dir
        self.storage_dir.mkdir(exist_ok=True)

    def save_file(self, file) -> str:
        document_id = str(uuid4())
        file_extension = Path(file.filename).suffix
        unique_filename = f"{document_id}{file_extension}"
        file_path = self.storage_dir / unique_filename

        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        return document_id,str(file_path)

    def delete_file(self, file_path: str) -> None:
        path = Path(file_path)
        if path.exists():
            path.unlink()