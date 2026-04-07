"""Ford C727 — Harmonized Claim Part Item table."""
import logging
import pandas as pd
from transforms.api import transform, Input, Output
logger = logging.getLogger(__name__)
C727_H = "/LG Energy Solution-33d359/[application] Agentic Claim Processing/Datasets/Customers/Ford/C727/Harmonized"
@transform.using(cost_table=Input("ri.foundry.main.dataset.f9322af6-d801-4b35-9ee4-a519f5d2fc6e"),output=Output(f"{C727_H}/Ford Claim Part Item_C727"))
def compute(cost_table, output):
    ct_df = cost_table.pandas()
    pr = ct_df[ct_df["Data"].str.startswith("Part",na=False)].sort_values(["Claim_ID","Line_No","Data"])
    res,cc,cl,it = [],None,None,{}
    fm = {"Part Code":"part_code","Part Description":"part_description","Part QTY":"part_qty","Part Cost":"part_cost","Part CPSC Code":"part_cpsc_code","Part Causal Flag":"part_causal_flag","Part Replace Indicator":"part_replace_indicator","Part Type":"part_type"}
    for _,r in pr.iterrows():
        cid=str(r.get("Claim_ID","")).strip(); ln=str(r.get("Line_No","")).strip()
        if cid!=cc or ln!=cl:
            if it: res.append(it)
            cc,cl=cid,ln; it={"claim_id":cid,"customer":"Ford","project":"C727","line_no":ln}
        m=fm.get(str(r.get("Data","")).strip())
        if m: it[m]=str(r.get("Value","")).strip()
    if it: res.append(it)
    output.write_table(pd.DataFrame(res)); logger.info("[C727 Part] Out:%d", len(res))
