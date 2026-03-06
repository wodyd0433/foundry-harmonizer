# # import polars as pl
# from transforms.api import Input, Output, LightweightInput, LightweightOutput, transform


# @transform.using(
#     output_dataset=Output("TARGET_DATASET_PATH"),
#     input_dataset=Input("SOURCE_DATASET_PATH"),
# )
# def compute(output_dataset: LightweightOutput, input_dataset: LightweightInput) -> None:
#     polars_df = input_dataset.polars()
#     output_dataset.write_table(polars_df.limit(10))

