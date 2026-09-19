"""Common Claim Mobility Item; no contribution to existing cost totals."""
import polars as pl
from transforms.api import Input, Output, transform

from myproject.schemas.claim_mobility_item import ClaimMobilityItem


@transform.using(
    pag=Input("ri.foundry.main.dataset.a4e33ec9-bfb1-4163-96d0-11980ccc1d70"),
    psa=Input("ri.foundry.main.dataset.67e09737-e00c-43ef-977f-a3bfe5054cc3"),
    fca=Input("ri.foundry.main.dataset.d11cea74-d3c4-45f1-8a7b-8bd67d9048a0"),
    output=Output("ri.foundry.main.dataset.6fa134da-26fb-4dec-aa52-880371a53530", checks=ClaimMobilityItem.checks()),
)
def compute(ctx, pag, psa, fca, output):
    result = pl.concat(
        [pag.polars(), psa.polars(), fca.polars()], how="vertical"
    ).sort("claim_pk", "mobility_seq")
    if result.is_empty():
        ctx.abort_job()
    output.write_table(result)
