"""PAG Claim Attachment — Link PDF Invoice attachments to claim & repair event PKs."""
import polars as pl
from transforms.api import Input, Output, transform
from ...schemas.claim_attachment import ClaimAttachment
from ...schemas.customer import Customer


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.7a6ce21d-9061-4853-bc9f-b7e2189a1fcd",
        checks=ClaimAttachment.checks(),
    ),
    pdf_invoice=Input("ri.foundry.main.dataset.2f92347a-7eed-45f6-a6ad-572300f6ba60"),
    common=Input("ri.foundry.main.dataset.4e9de603-b7b6-4121-b250-b7594c271357"),
)
def compute(output_dataset, pdf_invoice, common):
    # 0. Load PDF Invoice — one row per attachment
    inv = pdf_invoice.polars().select(
        "media_item_rid", "filename", "media_reference", "transaction_type", "debit_note_number",
    ).filter(pl.col("media_item_rid").is_not_null())

    # 1. Build debit_note_number → linked PKs mapping from Common table
    #    (common table is already grouped by vin/claimNo/debit_note_number)
    claims = common.polars().select("debit_note_number", "vin", "claimNo", "repairStartDate")

    # Build vin part: vin if not null, else "NoVIN"
    claims = claims.with_columns(
        pl.when(pl.col("vin").is_not_null())
          .then(pl.col("vin"))
          .otherwise(pl.lit("NoVIN"))
          .alias("_vin_part"),
    )

    # Build claim_pk: PAG-{vin or NoVIN}-{claimNo}
    claims = claims.with_columns(
        (pl.lit(Customer.PAG) + pl.lit("-") + pl.col("_vin_part")
         + pl.lit("-") + pl.col("claimNo").fill_null("")
        ).alias("_claim_pk"),
    )

    # Build repair_event_pk: PAG-{vin or NoVIN}-{repair_date or claimNo}
    claims = claims.with_columns(
        (pl.lit(Customer.PAG) + pl.lit("-") + pl.col("_vin_part")
         + pl.lit("-")
         + pl.coalesce(
               pl.col("repairStartDate").str.to_date("%Y-%m-%d", strict=False).cast(pl.Utf8),
               pl.col("claimNo"),
           )
        ).alias("_repair_pk"),
    )

    # Collect unique claim_pk and repair_event_pk per debit_note_number
    claim_pks = claims.select("debit_note_number", pl.col("_claim_pk").alias("_pk")).unique()
    repair_pks = claims.select("debit_note_number", pl.col("_repair_pk").alias("_pk")).unique()
    all_pks = pl.concat([claim_pks, repair_pks]).unique()

    pk_map = all_pks.group_by("debit_note_number").agg(
        pl.col("_pk").unique().alias("linked_pks"),
    )

    # 2. Join invoice with PK mapping
    inv = inv.join(pk_map, on="debit_note_number", how="left")

    # 3. Final select
    result = inv.select(
        pl.col("media_item_rid").alias("claim_attachment_pk"),
        pl.col("filename"),
        pl.col("media_reference"),
        pl.col("media_item_rid"),
        pl.col("transaction_type").alias("source"),
        pl.col("linked_pks"),
    )

    output_dataset.write_table(result)
