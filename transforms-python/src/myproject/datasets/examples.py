# # import polars as pl
# from transforms.api import Input, Output, transform, LightweightInput, LightweightOutput
# 
# 
# @transform.using(
#     output_dataset=Output("/LG Energy Solution-33d359/[application] Agentic Claim Processing/TARGET_DATASET_PATH"),
#     input_dataset=Input("/LG Energy Solution-33d359/[application] Agentic Claim Processing/SOURCE_DATASET_PATH"),
# )
# def compute(input_dataset: LightweightInput, output_dataset: LightweightOutput) -> None:
#     output_dataset.write_table(input_dataset.polars(lazy=True))
# 