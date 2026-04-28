"""PAG Translated Job Documentation — Translate job documentation fields to English using LLM (Incremental).

Optimisations applied:
- Null / empty-string values are skipped before calling the LLM (reduces API calls by ~46%).
- ThreadPoolExecutor provides true concurrent LLM API calls (no lock — HTTP calls are I/O-bound).
- Chunk-based processing keeps the Spark session alive during long-running LLM calls.
- Retry with backoff for transient errors; content-policy violations are gracefully skipped.
"""
import time
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed
from transforms.api import transform, Input, Output, incremental
from palantir_models.transforms import OpenAiGptChatLanguageModelInput
from palantir_models.models import OpenAiGptChatLanguageModel
from language_model_service_api.languagemodelservice_api_completion_v3 import GptChatCompletionRequest
from language_model_service_api.languagemodelservice_api import ChatMessage, ChatMessageRole
import logging

log = logging.getLogger(__name__)

# ── Column mapping: source column → output column ──
_SELECT_COLS = [
    "supplierNo", "vin", "claimNo", "debit_note_number",
    "repairStartDateFormatted", "customerStatementId", "warrantyFlag",
    "docuTypeCluster", "breakdownRelevant",
    "location_fes5Id", "location_locationTextBezeichnung",
    "symptom_schadensArtId", "symptom_symptomTextBezeichnung",
    "additionalInformation",
    "cau_location_fes5Id", "cau_location_locationTextBezeichnung",
    "cau_symptom_schadensArtId", "cau_symptom_symptomTextBezeichnung",
    "cau_additionalInformation",
    "cor_description",
]

_RENAME_MAP = {
    "supplierNo": "project",
    "repairStartDateFormatted": "repair_date",
    "docuTypeCluster": "docType",
    "breakdownRelevant": "breakdown",
    "location_fes5Id": "complaint_location_code",
    "location_locationTextBezeichnung": "complaint_location_text",
    "symptom_schadensArtId": "complaint_symptom_code",
    "symptom_symptomTextBezeichnung": "complaint_symptom_text",
    "additionalInformation": "complaint_furthur_information",
    "cau_location_fes5Id": "cause_location_code",
    "cau_location_locationTextBezeichnung": "cause_location_text",
    "cau_symptom_schadensArtId": "cause_symptom_code",
    "cau_symptom_symptomTextBezeichnung": "cause_symptom_text",
    "cau_additionalInformation": "cause_furthur_information",
    "cor_description": "repair_furthur_information",
}

# Columns to translate via LLM
_LLM_TRANSLATE_COLS = [
    "complaint_furthur_information",
    "cause_furthur_information",
    "repair_furthur_information",
]

_SYSTEM_PROMPT = """\
You are an expert translator specializing in automotive warranty claims and vehicle repair documentation.

TASK:
Translate the following text into clear, professional English.

RULES:
1. If the text is already in English, return it with only minimal grammar and spelling corrections.
2. If the text is in another language (German, Korean, Chinese, Japanese, etc.), translate it accurately into English.
3. If the text consists of fragments, abbreviations, or keywords rather than complete sentences, \
rewrite it as a clear, grammatically correct English sentence while preserving the original meaning.
4. Preserve all technical terms exactly as they appear, including:
   - Part numbers and part names (e.g., "HV battery module", "BMS", "FAP")
   - Error/fault codes (e.g., "P0A80", "U1234")
   - Diagnostic identifiers and system names
   - Abbreviations commonly used in automotive repair (e.g., "FSA", "VAL", "SZL")
5. Maintain the factual content — do not add, remove, or interpret information.
6. Return ONLY the translated/refined text. Do NOT include any commentary, explanation, labels, or metadata."""

# ── Tuning knobs ──
_MAX_WORKERS = 10          # Concurrent LLM threads (true parallelism — no lock)
_CHUNK_SIZE = 5000         # Rows per chunk — Spark heartbeat is refreshed between chunks
_MAX_RETRIES = 3           # Retry count for transient errors (timeout, rate limit)
_RETRY_BACKOFF = 2.0       # Exponential backoff base (seconds)


def _needs_translation(text) -> bool:
    """Return True if the text is non-null and non-empty (worth translating)."""
    return text is not None and str(text).strip() != ""


def _translate_column(series, model, col_name):
    """Translate a single pandas Series using the LLM with thread-pool parallelism (no lock)."""
    mask = series.apply(_needs_translation)
    texts_to_translate = series[mask]
    n_total = len(series)
    n_skip = n_total - len(texts_to_translate)
    log.info("Column [%s]: %d rows total, %d skipped (null/empty), %d to translate",
             col_name, n_total, n_skip, len(texts_to_translate))

    if texts_to_translate.empty:
        return series

    def translate_single(text):
        """Call the LLM with retry logic for transient errors."""
        for attempt in range(_MAX_RETRIES):
            try:
                request = GptChatCompletionRequest(
                    [
                        ChatMessage(ChatMessageRole.SYSTEM, _SYSTEM_PROMPT),
                        ChatMessage(ChatMessageRole.USER, str(text)),
                    ]
                )
                resp = model.create_chat_completion(request)
                return resp.choices[0].message.content
            except Exception as e:
                err_str = str(e)
                # Content policy violation — skip permanently (no retry)
                if "invalid_prompt" in err_str or "usage policy" in err_str:
                    log.warning("Content policy violation, keeping original text: %.80s...", text)
                    return str(text)
                # Transient error — retry with backoff
                if attempt < _MAX_RETRIES - 1:
                    wait = _RETRY_BACKOFF ** (attempt + 1)
                    log.warning("Retry %d/%d for transient error: %s (wait %.1fs)",
                                attempt + 1, _MAX_RETRIES, type(e).__name__, wait)
                    time.sleep(wait)
                else:
                    log.error("All retries exhausted for text: %.80s... Error: %s", text, e)
                    return str(text)  # Keep original on final failure

    result_series = series.copy()
    results = {}
    with ThreadPoolExecutor(max_workers=_MAX_WORKERS) as executor:
        future_to_idx = {
            executor.submit(translate_single, text): idx
            for idx, text in texts_to_translate.items()
        }
        for i, future in enumerate(as_completed(future_to_idx)):
            idx = future_to_idx[future]
            try:
                results[idx] = future.result()
            except Exception as e:
                log.warning("Unexpected error for row %s in column [%s]: %s", idx, col_name, e)
                results[idx] = series[idx]

            if (i + 1) % 500 == 0:
                log.info("Column [%s]: %d / %d translations completed", col_name, i + 1, len(texts_to_translate))

    for idx, translated in results.items():
        result_series.at[idx] = translated

    log.info("Column [%s]: translation complete (%d translated)", col_name, len(results))
    return result_series


@incremental()
@transform(
    output=Output("ri.foundry.main.dataset.b3a8ff86-4d1d-4fef-8412-84a924071fff"),
    source_j1=Input("ri.foundry.main.dataset.0faf420b-80dc-41c8-91d8-251f067aacfa"),
    source_12v=Input("ri.foundry.main.dataset.c1d72ff3-f71f-4190-9894-fc53fe400030"),
    model=OpenAiGptChatLanguageModelInput("ri.language-model-service..language-model.gpt-5-4-nano"),
)
def compute(ctx, source_j1, source_12v, model: OpenAiGptChatLanguageModel, output):
    from pyspark.sql import functions as F

    # ── 1. Read rows — push supplierNo filter to Spark (before toPandas) ──
    supplier_filter = F.col("supplierNo").isin(["796710", "890460"])
    j1 = source_j1.dataframe().select(_SELECT_COLS).filter(supplier_filter).toPandas()
    v12 = source_12v.dataframe().select(_SELECT_COLS).filter(supplier_filter).toPandas()
    df = pd.concat([j1, v12], ignore_index=True)
    log.info("Total rows after filter: %d (J1=%d, 12V=%d)", len(df), len(j1), len(v12))

    if df.empty:
        return

    # ── 2. Map supplierNo → project name ──
    df["supplierNo"] = df["supplierNo"].map({"796710": "J1", "890460": "12V"})

    # ── 3. Rename columns ──
    df = df.rename(columns=_RENAME_MAP)

    # ── 4. Chunk-based LLM translation (no lock — true parallelism) ──
    chunks = [df.iloc[i:i + _CHUNK_SIZE] for i in range(0, len(df), _CHUNK_SIZE)]
    translated_chunks = []

    for chunk_idx, chunk in enumerate(chunks):
        log.info("Processing chunk %d / %d (%d rows)", chunk_idx + 1, len(chunks), len(chunk))
        chunk = chunk.copy()

        for col in _LLM_TRANSLATE_COLS:
            chunk[col] = _translate_column(chunk[col], model, col)

        translated_chunks.append(chunk)

        # Keep Spark session alive between chunks
        if chunk_idx < len(chunks) - 1:
            _ = ctx.spark_session.sql("SELECT 1").collect()
            log.info("Spark heartbeat sent after chunk %d", chunk_idx + 1)

    # ── 5. Combine and write output ──
    result_df = pd.concat(translated_chunks, ignore_index=True)
    log.info("Writing %d rows to output", len(result_df))
    out_df = ctx.spark_session.createDataFrame(result_df)
    output.write_dataframe(out_df)
    log.info("Output write complete")
