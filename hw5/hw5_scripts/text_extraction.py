import pytesseract
from PIL import Image
from pytesseract import Output  
from pathlib import Path  
import csv 
import re 

receipts_dir = Path("../vision_cpsc254/datasets/receipts")

output_path = Path(__file__).resolve().parent / "shopping_summary.csv"
rows = []

# finds prices 
price_pattern = re.compile(r"\$?\s*(\d+\.\d{2})\s*$")

for image_path in receipts_dir.iterdir():
    if image_path.is_file():
        print(f"Found: {image_path}")

    if not image_path.is_file() or image_path.suffix.lower() not in {".jpg"}: continue
    img = Image.open(image_path)

    text = pytesseract.image_to_string(img) 
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    # print(f"{text} \n\n")

    store = lines[0] if lines else image_path.stem 
    receipt_total = 0.0 

    for line in lines[1:]:
        match = price_pattern.search(line) 
        if match:
            amount = float(match.group(1))
            item = line[:match.start()].strip(" =:$")
            if item:
                rows.append({
                    "store": store,
                    "item": item,
                    "amount": f"{amount:.2f}",
                })
                receipt_total += amount 

    rows.append({
        "store": store,
        "item": "Total",
        "amount": f"{receipt_total:.2f}",
    })

    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=["store", "item", "amount"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved CSV to {output_path}")

    