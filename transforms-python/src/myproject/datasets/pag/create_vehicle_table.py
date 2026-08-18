"""PAG Vehicle — Build vehicle table from PAG Common Table."""
import polars as pl
from transforms.api import Input, Output, transform
from ...schemas.vehicle import Vehicle
from ...schemas.customer import Customer
from ._pk import is_unknown_vin


@transform.using(
    output_dataset=Output(
        "ri.foundry.main.dataset.1e2cd922-5b0e-4f50-b866-3d5a628313f4",
        checks=Vehicle.checks(),
    ),
    common=Input("ri.foundry.main.dataset.4e9de603-b7b6-4121-b250-b7594c271357"),
)
def compute(output_dataset, common):
    df = common.polars().select(
        "vin", "modelYear", "model", "dateOfManufacture", "dateOfSale", "customerDeliveryDate", "project",
    )

    # 1. Filter unknown vin — null이거나 자리 표시자 VIN이면 실제 차량이 아니므로 제외
    df = df.filter(~is_unknown_vin())

    # 2. Group by vin, take first for all other columns
    agg = df.group_by("vin").agg(
        pl.col("modelYear").drop_nulls().first(),
        pl.col("model").drop_nulls().first(),
        pl.col("dateOfManufacture").drop_nulls().first(),
        pl.col("dateOfSale").drop_nulls().first(),
        pl.col("customerDeliveryDate").drop_nulls().first(),
        pl.col("project").drop_nulls().first(),
    )

    # 3. Rename and cast to schema
    result = agg.select(
        pl.col("vin"),
        pl.col("modelYear").alias("model_year"),
        pl.col("model"),
        pl.col("dateOfManufacture").str.to_date("%Y-%m-%d", strict=False).alias("assembly_date"),
        pl.col("dateOfSale").str.to_date("%Y-%m-%d", strict=False).alias("warranty_start_date"),
        pl.col("dateOfSale").str.to_date("%Y-%m-%d", strict=False).alias("sold_date"),
        pl.col("customerDeliveryDate").str.to_date("%Y-%m-%d", strict=False).alias("customer_delivery_date"),
        pl.lit(Customer.PAG).alias(Vehicle.customer_id),
        pl.col("project").alias(Vehicle.project),
    )

    output_dataset.write_table(result)
