from typing import Any, Dict, List
from langchain_text_splitters import RecursiveCharacterTextSplitter


class DocumentChunker:
    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 64):
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", " ", ""],
        )

    def chunk_elements(
        self, elements: List[Dict[str, Any]], filename: str
    ) -> List[Dict[str, Any]]:
        chunks: List[Dict[str, Any]] = []
        chunk_idx = 0

        for el in elements:
            raw_text = el["text"]
            page_num = el.get("page_number", 1)
            section = el.get("section_header")

            splits = self.splitter.split_text(raw_text)

            for split in splits:
                if not split.strip():
                    continue

                chunks.append({
                    "chunk_index": chunk_idx,
                    "content": split.strip(),
                    "page_number": page_num,
                    "section_header": section,
                    "metadata": {
                        "source_file": filename,
                        "page": page_num,
                    },
                })
                chunk_idx += 1

        return chunks