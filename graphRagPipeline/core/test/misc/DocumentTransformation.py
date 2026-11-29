import os
import gc
from pypdf import PdfReader, PdfWriter
from docling.document_converter import DocumentConverter

# --- Configuration ---
INPUT_PDF = "web2-bhb.pdf"
OUTPUT_MD = "output.md"
CHUNK_SIZE = 10  # Reduce this to 25 or 10 if you still get out-of-memory errors


def process_massive_pdf():
    reader = PdfReader(INPUT_PDF)
    total_pages = len(reader.pages)
    converter = DocumentConverter()

    print(f"Total pages detected: {total_pages}. Starting chunked processing...")

    # Initialize the output Markdown file
    with open(OUTPUT_MD, "w", encoding="utf-8") as f:
        f.write(f"# Processed Document: {INPUT_PDF}\n\n")

    # Loop through the document in chunks
    for start_page in range(0, total_pages, CHUNK_SIZE):
        end_page = min(start_page + CHUNK_SIZE, total_pages)
        temp_pdf = f"temp_chunk_{start_page + 1}_{end_page}.pdf"

        # 1. Create a smaller PDF chunk physically
        writer = PdfWriter()
        for i in range(start_page, end_page):
            writer.add_page(reader.pages[i])

        with open(temp_pdf, "wb") as f:
            writer.write(f)

        print(f"Processing pages {start_page + 1} to {end_page}...")

        try:
            # 2. Process the small chunk with Docling
            result = converter.convert(temp_pdf)

            # 3. Append the result to the main Markdown file
            with open(OUTPUT_MD, "a", encoding="utf-8") as f:
                f.write(result.document.export_to_markdown())
                f.write("\n\n---\n\n")  # Adds a visual separator between chunks

        except Exception as e:
            print(f"Error processing chunk {start_page + 1}-{end_page}: {e}")

        finally:
            # 4. Clean up the temp file and force memory garbage collection
            if os.path.exists(temp_pdf):
                os.remove(temp_pdf)

            # This forces Python to dump the heavy objects from memory
            del result
            gc.collect()

    print("Finished processing all chunks! Your output.md is ready.")


if __name__ == "__main__":
    process_massive_pdf()