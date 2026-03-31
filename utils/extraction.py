import pdfplumber
from PIL import Image
import pytesseract
from io import BytesIO

# 🔴 IMPORTANT: set your tesseract path
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'


def extract_text_from_pdf(file_bytes):
    text = ""
    try:
        with pdfplumber.open(BytesIO(file_bytes)) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
    except Exception as e:
        print("PDF extraction error:", e)
    return text


def extract_text_from_image(file_bytes):
    try:
        image = Image.open(BytesIO(file_bytes)).convert("L")  # grayscale
        text = pytesseract.image_to_string(image)
        return text
    except Exception as e:
        print("Image OCR error:", e)
        return ""


def process_uploaded_report(uploaded_file):
    file_bytes = uploaded_file.getvalue()
    filename = uploaded_file.name.lower()

    # Try PDF first
    if filename.endswith(".pdf"):
        text = extract_text_from_pdf(file_bytes)

        # If PDF has no text → fallback to OCR
        if len(text.strip()) < 50:
            text = extract_text_from_image(file_bytes)
    else:
        # Image case
        text = extract_text_from_image(file_bytes)

    return text