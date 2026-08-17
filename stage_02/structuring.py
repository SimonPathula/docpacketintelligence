from __future__ import annotations

import re
from typing import Any, Dict, List, Sequence


def clean_text(text: Any) -> str:
    if text is None:
        return ""

    text = str(text)
    text = text.replace("\x00", " ")
    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    cleaned_lines = []

    for line in text.split("\n"):
        line = re.sub(r"[ \t]+", " ", line).strip()

        if line:
            cleaned_lines.append(line)

    return "\n".join(cleaned_lines).strip()

def is_list_line(line: str) -> bool:
    line = line.strip()

    pattern = r"^(?:[-*•▪◦‣]|\(?\d{1,3}[.)]|\(?[A-Za-z][.)])\s+"

    if re.match(pattern, line):
        return True

    ocr_bullet_pattern = r"^[.,‚„»+¢eEsS]\s+\S+"

    if re.match(ocr_bullet_pattern, line):
        return True

    return False

def is_table_like_line(line: str) -> bool:
    if line.count("|") >= 2:
        return True

    if "\t" in line:
        return True

    return False

def is_numbered_heading(line: str) -> bool:
    line = line.strip()

    if re.match(r"^\d+(?:\.\d+)+\s+\S+", line):
        return True

    if re.match(r"^\d+\s+[A-Z][a-zA-Z]", line):
        return True

    return False

def is_uppercase_heading(line: str) -> bool:
    line = line.strip()

    if not line or len(line) > 100:
        return False

    if is_list_line(line):
        return False

    letters = [char for char in line if char.isalpha()]

    if len(letters) < 5:
        return False

    return all(char.isupper() for char in letters)

def is_heading_line(line: str) -> bool:
    line = line.strip()

    if not line:
        return False

    if is_list_line(line):
        return False

    if is_table_like_line(line):
        return False

    if is_numbered_heading(line):
        return True

    if is_uppercase_heading(line):
        return True

    return False

def extract_elements(text: str) -> List[Dict[str, str]]:
    text = clean_text(text)

    if not text:
        return []

    lines = [line.strip() for line in text.split("\n") if line.strip()]

    elements = []
    paragraph_buffer = []

    def flush_paragraph():
        if not paragraph_buffer:
            return

        paragraph = " ".join(paragraph_buffer).strip()

        if paragraph:
            elements.append({
                "type": "paragraph",
                "text": paragraph
            })

        paragraph_buffer.clear()

    for line in lines:
        if is_heading_line(line):
            flush_paragraph()

            elements.append({
                "type": "heading",
                "text": line
            })

        elif is_list_line(line):
            flush_paragraph()

            elements.append({
                "type": "list",
                "text": line
            })

        elif is_table_like_line(line):
            flush_paragraph()

            elements.append({
                "type": "table",
                "text": line
            })

        else:
            paragraph_buffer.append(line)

    flush_paragraph()

    return elements

def make_page(position: int, text: str, boundary_confidence: float | None = None) -> Dict[str, Any]:
    page = {
        "page_number": int(position),
        "text": clean_text(text),
        "elements": extract_elements(text)
    }

    if boundary_confidence is not None:
        page["boundary_confidence"] = float(boundary_confidence)

    return page

def group_pages(rows: Sequence[Dict[str, Any]], boundary_predictions: Sequence[int], boundary_probabilities: Sequence[float]) -> List[Dict[str, Any]]:
    if not rows:
        return []

    if len(boundary_predictions) != len(rows):
        raise ValueError("Number of boundary predictions does not match number of pages.")

    documents = []
    current_document = None
    stream_document_counts = {}
    previous_stream = None

    for index, row in enumerate(rows):
        stream_id = str(row["stream_id"])
        position = int(row["position"])

        new_stream = stream_id != previous_stream
        boundary = int(boundary_predictions[index])

        if new_stream:
            boundary = 1

        if current_document is None or boundary == 1:
            if current_document is not None:
                documents.append(current_document)

            stream_document_counts[stream_id] = stream_document_counts.get(stream_id, 0) + 1
            document_number = stream_document_counts[stream_id]

            document_id = f"{stream_id}_doc_{document_number:04d}"

            current_document = {
                "document_id": document_id,
                "pages": [],
                "metadata": {
                    "stream_id": stream_id,
                    "page_start": position,
                    "page_end": position,
                    "page_count": 0
                }
            }

        probability = float(boundary_probabilities[index])
        confidence = probability if boundary == 1 else 1.0 - probability

        page = make_page(
            position,
            row["text"],
            confidence
        )

        current_document["pages"].append(page)
        current_document["metadata"]["page_end"] = position
        current_document["metadata"]["page_count"] += 1

        previous_stream = stream_id

    if current_document is not None:
        documents.append(current_document)

    return documents

def build_chunks(documents: Sequence[Dict[str, Any]], max_chars: int = 1800) -> List[Dict[str, Any]]:
    chunks = []

    for document in documents:
        document_id = document["document_id"]

        buffer = []
        element_types = []
        pages = []
        current_section = None
        chunk_number = 0

        def flush():
            nonlocal chunk_number

            if not buffer:
                return

            chunk_number += 1

            chunks.append({
                "chunk_id": f"{document_id}_chunk_{chunk_number:04d}",
                "document_id": document_id,
                "page_start": min(pages),
                "page_end": max(pages),
                "section": current_section,
                "element_types": sorted(set(element_types)),
                "text": "\n".join(buffer).strip()
            })

            buffer.clear()
            element_types.clear()
            pages.clear()

        for page in document["pages"]:
            page_number = int(page["page_number"])

            for element in page["elements"]:
                element_type = element["type"]
                element_text = element["text"].strip()

                if not element_text:
                    continue

                if element_type == "heading":
                    if buffer:
                        flush()

                    current_section = element_text

                candidate = "\n".join(buffer + [element_text])

                if buffer and len(candidate) > max_chars:
                    flush()

                buffer.append(element_text)
                element_types.append(element_type)
                pages.append(page_number)

        flush()

    return chunks
    """
    Convert structured documents into retrieval chunks.

    Chunks preserve:

        document_id
        page_start
        page_end
        section
        element_types
        text
    """

    chunks = []

    for document in documents:

        document_id = (
            document["document_id"]
        )

        buffer = []

        element_types = []

        pages = []

        current_section = None

        chunk_number = 0

        def flush():

            nonlocal chunk_number

            if not buffer:
                return

            chunk_number += 1

            chunks.append(
                {
                    "chunk_id": (
                        f"{document_id}"
                        f"_chunk_"
                        f"{chunk_number:04d}"
                    ),
                    "document_id": document_id,
                    "page_start": min(pages),
                    "page_end": max(pages),
                    "section": current_section,
                    "element_types": sorted(set(element_types)),
                    "text": "\n".join(buffer).strip()
                }
            )
            buffer.clear()
            element_types.clear()
            pages.clear()

        for page in document["pages"]:

            page_number = int(page["page_number"])

            for element in page["elements"]:

                element_type = element["type"]

                element_text = element["text"].strip()

                if not element_text:
                    continue

                # A heading starts a new section.
                if element_type == "heading":
                    if buffer:
                        flush()
                    current_section = (element_text)

                candidate = "\n".join(buffer + [element_text])

                # Keep blocks together until
                # the maximum chunk size.
                if (buffer and len(candidate) > max_chars):
                    flush()

                buffer.append(element_text)

                element_types.append(element_type)

                pages.append(page_number)
        flush()

    return chunks