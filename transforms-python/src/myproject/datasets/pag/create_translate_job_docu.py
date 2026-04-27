"""PAG Translated Job Documentation — Translate job documentation fields to English using LLM (Incremental)."""
import pandas as pd
from transforms.api import transform, Input, Output, incremental
from palantir_models.transforms import OpenAiGptChatLanguageModelInput
from palantir_models.models import OpenAiGptChatLanguageModel
from language_model_service_api.languagemodelservice_api_completion_v3 import GptChatCompletionRequest
from language_model_service_api.languagemodelservice_api import ChatMessage, ChatMessageRole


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


@incremental()
@transform(
    output=Output("ri.foundry.main.dataset.b3a8ff86-4d1d-4fef-8412-84a924071fff"),
    source_j1=Input("ri.foundry.main.dataset.0faf420b-80dc-41c8-91d8-251f067aacfa"),
    source_12v=Input("ri.foundry.main.dataset.c1d72ff3-f71f-4190-9894-fc53fe400030"),
    model=OpenAiGptChatLanguageModelInput("ri.language-model-service..language-model.gpt-5-4-nano"),
)
def compute(ctx, source_j1, source_12v, model: OpenAiGptChatLanguageModel, output):
    # ── 1. Read rows from both sources ──
    #   Incremental mode (default): reads only new/added rows since last build
    #   Non-incremental mode (first run or after snapshot): reads all rows
    j1 = source_j1.dataframe().select(_SELECT_COLS).toPandas()
    v12 = source_12v.dataframe().select(_SELECT_COLS).toPandas()
    df = pd.concat([j1, v12], ignore_index=True)

    # ── 2. Filter by supplierNo and map to project name ──
    df = df[df["supplierNo"].isin(["796710", "890460"])].copy()
    if df.empty:
        # No relevant new data — skip writing to avoid empty transactions
        return
    df["supplierNo"] = df["supplierNo"].map({"796710": "J1", "890460": "12V"})

    # ── 3. Rename columns ──
    df = df.rename(columns=_RENAME_MAP)

    # ── 4. LLM translation for specified columns ──
    def translate(text):
        if text is None or str(text).strip() == "":
            return text
        request = GptChatCompletionRequest(
            [
                ChatMessage(ChatMessageRole.SYSTEM, _SYSTEM_PROMPT),
                ChatMessage(ChatMessageRole.USER, str(text)),
            ]
        )
        resp = model.create_chat_completion(request)
        return resp.choices[0].message.content

    for col in _LLM_TRANSLATE_COLS:
        df[col] = df[col].apply(translate)

    # ── 5. Write output ──
    #   Incremental mode: appends new translated rows (modify)
    #   Non-incremental mode: replaces entire output (replace)
    out_df = ctx.spark_session.createDataFrame(df)
    output.write_dataframe(out_df)
