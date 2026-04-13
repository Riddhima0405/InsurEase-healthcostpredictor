import re

def extract_glucose(text):
    text = text.lower()

    # 🔽 Strong patterns (prioritized)
    patterns = [
        r"(fasting blood sugar)[^\d]{0,20}(\d+\.?\d*)",
        r"(blood sugar)[^\d]{0,20}(\d+\.?\d*)",
        r"(glucose)[^\d]{0,20}(\d+\.?\d*)",
        r"(fbs)[^\d]{0,20}(\d+\.?\d*)",
        r"(rbs)[^\d]{0,20}(\d+\.?\d*)",
    ]

    matches = []

    for pattern in patterns:
        found = re.findall(pattern, text)
        for match in found:
            try:
                value = float(match[1])
                matches.append(value)
            except:
                continue

    # 🔽 Return the MOST RELEVANT (usually highest value)
    if matches:
        return max(matches)

    return None


# 🔹 Extract Blood Pressure
def extract_bp(text):
    match = re.search(r'(\d{2,3})\s*/\s*(\d{2,3})', text)
    if match:
        return int(match.group(1)), int(match.group(2))

    return None, None


# 🔹 Extract BMI
def extract_bmi(text):
    text = text.lower()

    # 🎯 Priority 1: exact "BMI: value"
    match = re.search(r'bmi\s*[:\-]?\s*(\d{1,2}\.\d+)', text)
    if match:
        return float(match.group(1))

    # 🎯 Priority 2: fallback line-based (safe)
    lines = text.split("\n")
    for line in lines:
        if "bmi" in line:
            nums = re.findall(r'\d{1,2}\.\d+', line)
            if nums:
                return float(nums[0])  # pick decimal first

    return None

#Extract Diabetes
def detect_diabetic(glucose):
    if glucose is None:
        return None
    return "yes" if glucose > 126 else "no"

def clean_text(text):
    import re
    
    text = text.lower()
    text = re.sub(r'\s+', ' ', text)   # remove extra spaces
    text = text.strip()
    
    return text