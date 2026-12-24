"""Draws ground truth into PDF pages. Four layouts; T4 is held out from classifier training."""
import random
from datetime import date
from pathlib import Path

import pymupdf
import numpy as np
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

from tradedoc import config

TEMPLATES = ["T1", "T2", "T3", "T4"]
TITLES = {"commercial_invoice": "COMMERCIAL INVOICE", "letter_of_credit": "IRREVOCABLE LETTER OF CREDIT",
          "bill_of_lading": "BILL OF LADING", "packing_list": "PACKING LIST"}
# printed key -> (label in T1, T2, T3, T4)
LABELS = {
    "commercial_invoice": {
        "invoice_number": ("Invoice Number", "Invoice No", "Invoice No", "Inv. Ref"),
        "invoice_date": ("Invoice Date", "Date of Invoice", "Invoice Date", "Dated"),
        "exporter": ("Exporter", "Exporter", "Seller", "Seller"),
        "importer": ("Importer", "Importer", "Buyer", "Buyer"),
        "goods_description": ("Description of Goods", "Goods Description", "Description of Goods", "Merchandise"),
        "quantity": ("Quantity", "Total Quantity", "Quantity", "Qty Shipped"),
        "unit_price": ("Unit Price", "Unit Price", "Price per Unit", "Rate"),
        "total_amount": ("Total Amount", "Invoice Total", "Total Amount", "Amount Payable"),
        "country_of_origin": ("Country of Origin", "Origin", "Country of Origin", "Goods Origin")},
    "letter_of_credit": {
        "lc_number": ("LC Number", "Credit Number", "LC No", "Documentary Credit No"),
        "applicant": ("Applicant", "Applicant", "Applicant", "Opened by Order of"),
        "beneficiary": ("Beneficiary", "Beneficiary", "Beneficiary", "In Favour of"),
        "lc_amount": ("LC Amount", "Credit Amount", "Amount of Credit", "Credit Value"),
        "goods_description": ("Description of Goods", "Goods Description", "Description of Goods", "Merchandise"),
        "permitted_quantity": ("Permitted Quantity", "Maximum Quantity", "Permitted Quantity", "Quantity Allowed"),
        "latest_shipment_date": ("Latest Shipment Date", "Latest Date of Shipment", "Latest Shipment Date", "Ship Not Later Than"),
        "expiry_date": ("Expiry Date", "Date of Expiry", "Expiry Date", "Valid Until"),
        "tolerance_percent": ("Tolerance", "Tolerance", "Tolerance", "Permitted Variation")},
    "bill_of_lading": {
        "bl_number": ("B/L Number", "B/L No", "Bill of Lading No", "BL Reference"),
        "shipper": ("Shipper", "Shipper", "Shipper", "Consignor"),
        "consignee": ("Consignee", "Consignee", "Consignee", "Consigned to"),
        "notify_party": ("Notify Party", "Notify Party", "Notify Party", "Also Notify"),
        "vessel_name": ("Vessel Name", "Vessel", "Ocean Vessel", "Carrying Vessel"),
        "port_of_loading": ("Port of Loading", "Port of Loading", "Port of Loading", "Loading Port"),
        "port_of_discharge": ("Port of Discharge", "Port of Discharge", "Port of Discharge", "Discharge Port"),
        "goods_description": ("Description of Goods", "Goods Description", "Description of Goods", "Said to Contain"),
        "gross_weight": ("Gross Weight", "Gross Weight", "Gross Weight", "Gross Wt"),
        "net_weight": ("Net Weight", "Net Weight", "Net Weight", "Net Wt"),
        "on_board_date": ("Shipped on Board Date", "On Board Date", "Shipped on Board", "Laden on Board")},
    "packing_list": {
        "packing_list_number": ("Packing List Number", "Packing List No", "Packing List No", "PL Reference"),
        "exporter": ("Exporter", "Exporter", "Seller", "Seller"),
        "importer": ("Importer", "Importer", "Buyer", "Buyer"),
        "goods_description": ("Description of Goods", "Goods Description", "Description of Goods", "Merchandise"),
        "package_count": ("Number of Packages", "Total Packages", "No of Packages", "Package Count"),
        "quantity": ("Quantity", "Total Quantity", "Quantity", "Qty Packed"),
        "gross_weight": ("Gross Weight", "Gross Weight", "Gross Weight", "Gross Wt"),
        "net_weight": ("Net Weight", "Net Weight", "Net Weight", "Net Wt"),
        "dimensions": ("Dimensions", "Carton Dimensions", "Dimensions", "Carton Size")},
}
FOOTERS = {
    "commercial_invoice": "We certify that the particulars stated above are true and correct.",
    "letter_of_credit": "We hereby engage to honour complying presentations made under this credit.",
    "bill_of_lading": "Received by the carrier in apparent good order for carriage by sea.",
    "packing_list": "Cargo packed in export standard cartons. Handle with care.",
}


def format_date(iso: str, style: int) -> str:
    day = date.fromisoformat(iso)
    return [day.strftime("%d %b %Y"), day.isoformat(), day.strftime("%d/%m/%Y"), day.strftime("%d-%b-%Y")][style]


def printed_values(category: str, fields: dict, style: int) -> dict:
    """Convert typed ground truth into the strings that appear on the page."""
    out = {}
    for key in LABELS[category]:
        value = fields.get(key)
        if value is None:
            continue
        if key.endswith("date"):
            out[key] = format_date(value, style)
        elif key in ("quantity", "permitted_quantity"):
            out[key] = f"{value:,} {fields['unit']}"
        elif key in ("total_amount", "lc_amount", "unit_price"):
            out[key] = f"{fields['currency']} {value:,.2f}"
        elif key.endswith("weight"):
            out[key] = f"{value:,.1f} KG"
        elif key == "tolerance_percent":
            out[key] = f"+/- {value} PCT" if value else "NIL"
        else:
            out[key] = str(value)
    return out


def render_pdf(category: str, fields: dict, template: str, path: Path, rng: random.Random) -> None:
    width, height = A4
    pdf = canvas.Canvas(str(path), pagesize=A4, invariant=1)
    number = TEMPLATES.index(template)
    values = printed_values(category, fields, number)
    rows = [(LABELS[category][key][number], values[key], key) for key in values]
    issuer = fields.get("exporter") or fields.get("beneficiary") or fields.get("shipper") or ""
    title = TITLES[category]

    if template == "T1":
        pdf.setFont("Helvetica-Bold", 18)
        pdf.drawCentredString(width / 2, height - 60, title)
        pdf.line(50, height - 74, width - 50, height - 74)
        y = height - 115
        pdf.setFont("Helvetica", 11)
        for label, value, _ in rows:
            pdf.drawString(60, y, f"{label}: {value}")
            y -= 30
    elif template == "T2":
        pdf.setFillGray(0.2)
        pdf.rect(0, height - 90, width, 90, fill=1, stroke=0)
        pdf.setFillGray(1)
        pdf.setFont("Helvetica-Bold", 20)
        pdf.drawString(45, height - 55, title)
        pdf.setFillGray(0)
        pdf.setFont("Helvetica", 10)
        y, column = height - 130, 0
        for label, value, key in rows:
            full = key in ("goods_description", "exporter", "importer", "applicant", "beneficiary",
                           "shipper", "consignee", "notify_party")
            if full and column:
                y, column = y - 34, 0
            pdf.drawString(45 + 280 * column, y, f"{label}: {value}")
            if full or column:
                y, column = y - 34, 0
            else:
                column = 1
        if column:
            y -= 34
    elif template == "T3":
        pdf.rect(40, height - 85, width - 80, 45)
        pdf.setFont("Times-Bold", 19)
        pdf.drawCentredString(width / 2, height - 70, title)
        y = height - 120
        for i in range(0, len(rows), 2):
            for column, (label, value, _) in enumerate(rows[i:i + 2]):
                x = 40 + column * 258
                pdf.rect(x, y - 30, 258, 46)
                pdf.setFont("Times-Bold", 9)
                pdf.drawString(x + 8, y + 3, label)
                pdf.setFont("Times-Roman", 12)
                pdf.drawString(x + 8, y - 19, value)
            y -= 46
        y -= 20
    else:  # T4
        pdf.setFont("Helvetica", 11)
        pdf.drawString(45, height - 50, issuer)
        pdf.setFont("Times-Bold", 17)
        pdf.drawRightString(width - 45, height - 90, title)
        y = height - 140
        for label, value, _ in rows:
            pdf.setFillGray(0.9)
            pdf.rect(45, y - 8, 165, 24, fill=1, stroke=1)
            pdf.setFillGray(0)
            pdf.rect(210, y - 8, width - 255, 24)
            pdf.setFont("Helvetica-Bold", 10)
            pdf.drawString(52, y, label)
            pdf.setFont("Helvetica", 11)
            pdf.drawString(222, y, value)
            y -= 24
        y -= 20

    pdf.setFont("Helvetica-Oblique", 9)
    pdf.drawString(50, y - 30, FOOTERS[category])
    pdf.drawString(50, y - 46, "Fictitious sample generated for software testing only.")
    pdf.drawString(width - 220, 90 + rng.randrange(0, 40), "Authorised Signatory")
    pdf.save()


def pdf_to_images(path: Path | str, dpi: int = config.DPI, max_pages: int = config.MAX_PAGES) -> list[np.ndarray]:
    """Rasterise PDF pages to RGB arrays."""
    images = []
    with pymupdf.open(path) as document:
        for page in list(document)[:max_pages]:
            zoom = dpi / 72
            if page.rect.width * zoom * page.rect.height * zoom > config.MAX_PIXELS:
                raise ValueError("Page is too large to render")
            pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), colorspace=pymupdf.csRGB, alpha=False)
            images.append(np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3).copy())
    return images
