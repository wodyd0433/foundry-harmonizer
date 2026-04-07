"""Ford C727 — Harmonized Claim Labor Item table."""
import logging
import pandas as pd
from transforms.api import transform, Input, Output
logger = logging.getLogger(__name__)
C727_H = "/LG Energy Solution-33d359/[application] Agentic Claim Processing/Datasets/Customers/Ford/C727/Harmonized"
@transform.using(basic_info=Input("ri.foundry.main.dataset.be51093d-cbb6-4ed2-ae17-3fdc6be089c6"),cost_table=Input("ri.foundry.main.dataset.f9322af6-d801-4b35-9ee4-a519f5d2fc6e"),output=Output(f"{C727_H}/Ford Claim Labor Item_C727"))
def compute(basic_info, cost_table, output):
    bi_df = basic_info.pandas(); ct_df = cost_table.pandas()
    vl = {str(r.get("Claim_Key","")).strip():str(r.get("VIN","")).strip() for _,r in bi_df.iterrows()}
    lr = ct_df[ct_df["Data"].str.startswith("Labor",na=False)].sort_values(["Claim_ID","Line_No","Data"])
    res,cc,cl,it = [],None,None,{}
    fm = {"Labor Op Code":"labor_op_code","Labor Description":"labor_description","Labor Hours":"labor_hours","Labor Cost":"labor_cost","Labor Type":"labor_type"}
    for _,r in lr.iterrows():
        cid=str(r.get("Claim_ID","")).strip(); ln=str(r.get("Line_No","")).strip()
        if cid!=cc or ln!=cl:
            if it: res.append(it)
            cc,cl=cid,ln; it={"claim_id":cid,"vin":vl.get(cid,""),"customer":"Ford","project":"C727","line_no":ln}
        m=fm.get(str(r.get("Data","")).strip())
        if m: it[m]=str(r.get("Value","")).strip()
    if it: res.append(it)
    output.write_table(pd.DataFrame(res)); logger.info("[C727 Labor] Out:%d", len(res))
