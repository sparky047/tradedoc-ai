"""Streamlit dashboard. It only calls the API; no business logic lives here."""
import os

import pandas as pd
import requests
import streamlit as st

API = os.getenv("TRADEDOC_API_URL", "http://127.0.0.1:8000")
ICONS = {"MATCH": "green", "DISCREPANCY": "red", "REQUIRES_REVIEW": "orange",
         "NOT_APPLICABLE": "gray", "INSUFFICIENT_INFORMATION": "violet"}


def call(method: str, path: str, **kwargs):
    """Return JSON, or show the API error and return None."""
    try:
        response = requests.request(method, API + path, timeout=300, **kwargs)
    except requests.RequestException:
        st.error(f"Cannot reach the backend at {API}. Start it first.")
        st.stop()
    if response.ok:
        return response.json()
    try:
        detail = response.json().get("detail", response.text)
    except ValueError:
        detail = response.text
    st.error(f"{response.status_code}: {detail}")
    return None


def pick_transaction():
    transactions = call("GET", "/transactions") or []
    if not transactions:
        st.info("Create a transaction on the Upload page first.")
        st.stop()
    return st.selectbox("Transaction", transactions, format_func=lambda t: f"{t['id']} - {t['reference']}")


def home():
    st.header("Home dashboard")
    stats = call("GET", "/stats")
    columns = st.columns(5)
    for column, (label, key) in zip(columns, [("Transactions", "transactions"), ("Documents", "documents"),
                                              ("Processed", "processed"), ("Discrepancies", "discrepancies"),
                                              ("Need review", "needs_review")]):
        column.metric(label, stats[key])
    st.caption("Discrepancies counts the findings in current verification reports.")


def upload():
    st.header("Document upload")
    with st.form("new"):
        reference = st.text_input("New transaction reference")
        if st.form_submit_button("Create transaction") and reference:
            if call("POST", "/transactions", json={"reference": reference}):
                st.success("Created")
    transaction = pick_transaction()
    files = st.file_uploader("PDF or image files", type=["pdf", "png", "jpg", "jpeg"], accept_multiple_files=True)
    if st.button("Upload and process", disabled=not files):
        for file in files:
            document = call("POST", f"/transactions/{transaction['id']}/documents",
                            files={"file": (file.name, file.getvalue())})
            if document:
                with st.spinner(f"Processing {file.name}"):
                    call("POST", f"/documents/{document['id']}/process")
    documents = call("GET", f"/transactions/{transaction['id']}/documents")
    if documents:
        st.dataframe(pd.DataFrame(documents)[["id", "filename", "status", "category", "confidence", "message"]],
                     hide_index=True)


def details():
    st.header("Document details")
    transaction = pick_transaction()
    documents = call("GET", f"/transactions/{transaction['id']}/documents")
    if not documents:
        st.info("No documents uploaded yet.")
        return
    chosen = st.selectbox("Document", documents, format_func=lambda d: f"{d['id']} - {d['filename']}")
    document = call("GET", f"/documents/{chosen['id']}")
    left, middle, right = st.columns(3)
    left.metric("Category", (document["category"] or "not processed").replace("_", " "))
    middle.metric("Model confidence", "-" if document["confidence"] is None else f"{document['confidence']:.1%}")
    right.metric("Status", document["status"])
    if document["message"]:
        st.warning(document["message"])
    categories = ["automatic", "commercial_invoice", "letter_of_credit", "bill_of_lading", "packing_list"]
    override = st.selectbox("Category to use when reprocessing", categories)
    if st.button("Process again"):
        params = {} if override == "automatic" else {"category": override}
        if call("POST", f"/documents/{document['id']}/process", params=params):
            st.rerun()
    entities = call("GET", f"/documents/{document['id']}/entities")
    if entities:
        frame = pd.DataFrame(entities)
        frame["value"] = frame["value"].map(lambda v: "" if v is None else str(v))
        st.dataframe(frame, hide_index=True)
    with st.expander("OCR text"):
        st.text(document["ocr_text"] or "")


def report():
    st.header("Verification report")
    transaction = pick_transaction()
    if st.button("Run verification"):
        call("POST", f"/transactions/{transaction['id']}/verify")
    data = None
    response = requests.get(f"{API}/transactions/{transaction['id']}/report", timeout=60)
    if response.ok:
        data = response.json()
    if not data:
        st.info("No report yet. Process the documents, then run verification.")
        return
    st.subheader(f"Overall: :{ICONS[data['summary']['overall']]}[{data['summary']['overall']}]")
    for warning in data["warnings"]:
        st.warning(warning)
    order = ["DISCREPANCY", "REQUIRES_REVIEW", "INSUFFICIENT_INFORMATION", "MATCH", "NOT_APPLICABLE"]
    for item in sorted(data["results"], key=lambda r: order.index(r["status"])):
        with st.container(border=True):
            st.markdown(f"**{item['field']}** :{ICONS[item['status']]}[{item['status']}]")
            st.write(item["explanation"])
            with st.expander("Compared values and evidence"):
                st.json({"values": item["values"], "evidence": item["evidence"]})
    st.caption(data["disclaimer"])
    st.download_button("Download report (JSON)", response.content, f"report_{transaction['id']}.json")


PAGES = {"Home": home, "Upload": upload, "Document details": details, "Verification report": report}
st.set_page_config(page_title="TradeDoc AI", layout="wide")
st.sidebar.title("TradeDoc AI")
PAGES[st.sidebar.radio("Page", list(PAGES))]()
