
import pymupdf
from pathlib import Path

def extract_pdf_text(file_path: str) -> dict:
    """
    Extract text from a PDF document page by page.
    """

    # Convert string path into a Path object
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError("PDF file does not exist.")

    if not path.is_file():
        raise ValueError("Provided path is not a file.")

    pages = []

    try:
        with pymupdf.open(path) as pdf:

            total_pages = len(pdf)

            for page_number, page in enumerate(pdf, start=1):
                text = page.get_text("text").strip()

                if text:
                    pages.append({
                        "page_number": page_number,
                        "text": text
                    })

    except Exception as e:
        raise ValueError(
            f"Failed to extract PDF text: {e}"
        ) from e

    if not pages:
        raise ValueError(
            "No extractable text found. The PDF may contain scanned images."
        )

    return {
        "filename": path.name,
        "total_pages": total_pages,
        "extracted_pages": len(pages),
        "pages": pages
    }