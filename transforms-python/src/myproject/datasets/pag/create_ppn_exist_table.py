"""PAG PDF Invoice Action Flag — Determine if action is needed based on Common data matching."""
import polars as pl
from transforms.api import Input, Output, transform


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.94135fe1-74b6-4ef2-8796-cd06fb394dcb",
    ),
    pdf_invoice=Input("ri.foundry.main.dataset.76a9bc16-4d86-424d-9f22-f811ccacbf47"),
    common=Input("ri.foundry.main.dataset.4e9de603-b7b6-4121-b250-b7594c271357"),
)
def compute(output_dataset, pdf_invoice, common):
    pdf_df = pdf_invoice.polars()
    common_df = common.polars()

    # ── Rule 1 (Analysed): Check if delivery_number exists in Common's deliveryOrderNo ──
    analysed_common = common_df.filter(
        (pl.col("type") == "Analysed") & pl.col("deliveryOrderNo").is_not_null()
    ).select("deliveryOrderNo")
    delivery_order_nos = analysed_common.explode("deliveryOrderNo").get_column("deliveryOrderNo").unique().to_list()

    # ── Rule 2 (Nonrequested): Group Common by (dbn, part_installed, part_removed) → sum(invoiced_module_qty) ──
    nr_common = common_df.filter(pl.col("type") == "Nonrequested").select(
        "debit_note_number", "part_installed", "part_removed", "invoiced_module_qty"
    ).filter(
        pl.col("part_installed").is_not_null() & pl.col("part_removed").is_not_null()
    )
    nr_exploded = nr_common.explode("part_installed").explode("part_removed")
    nr_grouped = nr_exploded.group_by(
        ["debit_note_number", "part_installed", "part_removed"]
    ).agg(
        pl.col("invoiced_module_qty").sum().alias("common_qty_sum")
    )

    # ── Join PDF (Nonrequested) with grouped Common to get common_qty_sum ──
    pdf_df = pdf_df.join(
        nr_grouped,
        left_on=["debit_note_number", "part_number_installed", "part_number_removed"],
        right_on=["debit_note_number", "part_installed", "part_removed"],
        how="left",
    )

    # ── Apply action_flag logic ──
    result = pdf_df.with_columns(
        pl.when(pl.col("type") == "Analysed")
        .then(
            # Analysed: true if total != 0 AND delivery_number NOT in deliveryOrderNo
            pl.when(pl.col("total") == 0)
            .then(pl.lit(False))
            .otherwise(~pl.col("delivery_number").is_in(delivery_order_nos).fill_null(False))
        )
        .when(pl.col("type") == "Nonrequested")
        .then(
            # Nonrequested: false if total == 0 OR quantity == common_qty_sum, else true
            pl.when(
                (pl.col("total") == 0)
                | (pl.col("quantity").cast(pl.Float64) == pl.col("common_qty_sum"))
            )
            .then(pl.lit(False))
            .otherwise(pl.lit(True))
        )
        .otherwise(pl.lit(False))
        .alias("validation_flag")
    ).drop("common_qty_sum")

    # Move validation_flag to the first column
    cols = result.columns
    cols.remove("validation_flag")
    result = result.select(["validation_flag"] + cols)

    output_dataset.write_table(result)
