from app.services.pdf_info_extracter import extract_pdf_text

pdf_path = input("Enter PDF path: ").strip().strip('"')

result = extract_pdf_text(pdf_path)

print("Filename:", result["filename"])
print("Pages extracted:", result["total_pages"])

for page in result["pages"]:
    print(f"\n--- Page {page['page_number']} ---")
    print(page["text"][:500])