import pymupdf as fitz
from typing import Any, Dict, List
import fitz  # PyMuPDF


class DocumentParser:
    @staticmethod
    def parse_pdf(file_bytes: bytes) -> List[Dict[str, Any]]:
        doc = fitz.open(stream=file_bytes, filetype="pdf")
        extracted_elements: List[Dict[str, Any]] = []

        for page_num in range(len(doc)):
            page = doc[page_num]
            text = page.get_text("text").strip()

            if not text:
                continue

            extracted_elements.append({
                "page_number": page_num + 1,
                "text": text,
                "section_header": None,
            })

        doc.close()
        return extracted_elements

    @staticmethod
    def parse_txt(file_bytes: bytes) -> List[Dict[str, Any]]:
        text = file_bytes.decode("utf-8", errors="replace").strip()
        return [{"page_number": 1, "text": text, "section_header": None}]

    @classmethod
    def parse(cls, filename: str, file_bytes: bytes) -> List[Dict[str, Any]]:
        ext = filename.split(".")[-1].lower()
        if ext == "pdf":
            return cls.parse_pdf(file_bytes)
        elif ext in ["txt", "md"]:
            return cls.parse_txt(file_bytes)
        else:
            raise ValueError(f"Unsupported file format: {ext}")