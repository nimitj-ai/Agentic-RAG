import logging
from pathlib import Path
from typing import Dict, Any

logger = logging.getLogger(__name__)


class DocumentParser:
    """
    Document parser using Docling for rich document processing.
    Supports PDF, DOCX, PPTX, HTML, Markdown, images (via OCR), and plain text.
    Extracts structured content as Markdown with metadata (page numbers, headings).
    """

    def __init__(self):
        self._converter = None

    def _get_converter(self):
        """Lazy-initialize the Docling DocumentConverter (heavy import)."""
        if self._converter is None:
            try:
                from docling.document_converter import DocumentConverter
                self._converter = DocumentConverter()
                logger.info("Docling DocumentConverter initialized successfully.")
            except ImportError:
                logger.warning(
                    "Docling not installed. Falling back to basic text extraction. "
                    "Install with: pip install docling"
                )
                self._converter = "fallback"
        return self._converter

    def parse(self, file_path: Path) -> str:
        """
        Parse a document file and return extracted text as Markdown.

        Args:
            file_path: Path to the document file.

        Returns:
            Extracted text content as a Markdown string.
        """
        suffix = file_path.suffix.lower()

        # Plain text files don't need Docling
        if suffix == ".txt":
            with open(file_path, "r", encoding="utf-8") as f:
                return f.read()

        converter = self._get_converter()

        # Docling path
        if converter != "fallback":
            return self._parse_with_docling(file_path)

        # Fallback for PDF if Docling is unavailable
        if suffix == ".pdf":
            return self._parse_pdf_fallback(file_path)

        raise ValueError(f"Unsupported file type: {suffix}. Install Docling for full format support.")

    def _parse_with_docling(self, file_path: Path) -> str:
        """Parse document using Docling's DocumentConverter."""
        try:
            result = self._converter.convert(str(file_path))
            # Export as Markdown for rich structured text
            markdown_text = result.document.export_to_markdown()
            logger.info(
                f"Docling parsed '{file_path.name}': "
                f"{len(markdown_text)} chars extracted."
            )
            return markdown_text
        except Exception as e:
            logger.error(f"Docling parsing failed for '{file_path.name}': {e}")
            # Try fallback for PDFs
            if file_path.suffix.lower() == ".pdf":
                logger.info("Attempting PDF fallback parser...")
                return self._parse_pdf_fallback(file_path)
            raise

    def parse_with_metadata(self, file_path: Path) -> Dict[str, Any]:
        """
        Parse a document and return both text and structured metadata.

        Returns:
            Dict with 'text', 'metadata' (page_count, title, headings, tables_count).
        """
        suffix = file_path.suffix.lower()

        if suffix == ".txt":
            with open(file_path, "r", encoding="utf-8") as f:
                text = f.read()
            return {
                "text": text,
                "metadata": {
                    "file_name": file_path.name,
                    "file_type": "text/plain",
                    "page_count": 1,
                    "title": file_path.stem,
                },
            }

        converter = self._get_converter()

        if converter != "fallback":
            return self._parse_with_metadata_docling(file_path)

        # Fallback
        text = self._parse_pdf_fallback(file_path) if suffix == ".pdf" else ""
        return {
            "text": text,
            "metadata": {
                "file_name": file_path.name,
                "file_type": suffix,
                "page_count": 0,
                "title": file_path.stem,
            },
        }

    def _parse_with_metadata_docling(self, file_path: Path) -> Dict[str, Any]:
        """Parse with Docling and extract structured metadata."""
        try:
            result = self._converter.convert(str(file_path))
            doc = result.document
            markdown_text = doc.export_to_markdown()

            # Extract metadata
            metadata = {
                "file_name": file_path.name,
                "file_type": file_path.suffix.lower(),
                "title": file_path.stem,
                "page_count": 0,
                "headings": [],
            }

            # Try to extract page count and headings from Docling's document model
            try:
                if hasattr(doc, "pages"):
                    metadata["page_count"] = len(doc.pages)
            except Exception:
                pass

            return {
                "text": markdown_text,
                "metadata": metadata,
            }
        except Exception as e:
            logger.error(f"Docling metadata extraction failed: {e}")
            return {
                "text": self._parse_pdf_fallback(file_path) if file_path.suffix.lower() == ".pdf" else "",
                "metadata": {"file_name": file_path.name, "file_type": file_path.suffix.lower()},
            }

    @staticmethod
    def _parse_pdf_fallback(file_path: Path) -> str:
        """Fallback PDF parser using pypdf."""
        try:
            from pypdf import PdfReader

            reader = PdfReader(file_path)
            text = ""
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
            return text
        except ImportError:
            raise RuntimeError(
                "Neither Docling nor pypdf is available. "
                "Install one: pip install docling or pip install pypdf"
            )