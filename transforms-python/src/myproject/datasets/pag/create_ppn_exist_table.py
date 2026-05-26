"""PAG PDF Invoice PPN Exist — Check if delivery_number exists in Common deliveryOrderNo list."""
import polars as pl
from transforms.api import Input, Output, transform


@transform.using(
    output_dataset=Output(
        "/LG Energy Solution-33d359/[application] Agentic Claim Processing/Datasets/Customers/PAG/Email/PDF Invoice PPN Exist",
    ),
    pdf_invoice=Input("ri.foundry.main.dataset.76a9bc16-4d86-424d-9f22-f811ccacbf47"),
    common=Input("ri.foundry.main.dataset.4e9de603-b7b6-4121-b250-b7594c271357"),
)
def compute(output_dataset, pdf_invoice, common):
    # Read PDF Invoice Parsed Detailed Part
    pdf_df = pdf_invoice.polars()

    # Read Common dataset and extract all unique deliveryOrderNo values (Array[String])
    common_df = common.polars().select("deliveryOrderNo").filter(pl.col("deliveryOrderNo").is_not_null())
    delivery_order_nos = common_df.explode("deliveryOrderNo").get_column("deliveryOrderNo").unique().to_list()

    # Add ppn_exist column: true if delivery_number is in deliveryOrderNo list, false otherwise
    result = pdf_df.with_columns(
        pl.col("delivery_number").is_in(delivery_order_nos).fill_null(False).alias("ppn_exist")
    )

    output_dataset.write_table(result)
