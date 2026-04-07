"""Ford C727 — Harmonized Vehicle table."""
import json, logging
import pandas as pd
from transforms.api import transform, Input, Output
logger = logging.getLogger(__name__)
C727_H = "/LG Energy Solution-33d359/[application] Agentic Claim Processing/Datasets/Customers/Ford/C727/Harmonized"
@transform.using(basic_info=Input("ri.foundry.main.dataset.be51093d-cbb6-4ed2-ae17-3fdc6be089c6"),claim_info_json=Input("ri.foundry.main.dataset.26e5519e-187e-4782-a5f4-1bf80a342ff6"),output=Output(f"{C727_H}/Ford Vehicle_C727"))
def compute(basic_info, claim_info_json, output):
    bi_df = basic_info.pandas(); ci_df = claim_info_json.pandas()
    vi = {}
    for _, r in ci_df.iterrows():
        v = str(r.get("vin","")).strip()
        if not v or v in vi: continue
        j = r.get("json","")
        if not j or j in ("undefined","null",""): continue
        try:
            d = json.loads(j) if isinstance(j,str) else j; vi[v]={"model_year":str(d.get("modelYear","")),"production_date":str(d.get("prodDt",""))}
        except: pass
    res = [{"vin":str(v).strip(),"customer":"Ford","project":"C727","model_year":vi.get(str(v).strip(),{}).get("model_year",""),"production_date":vi.get(str(v).strip(),{}).get("production_date","")} for v in bi_df["VIN"].dropna().unique()]
    output.write_table(pd.DataFrame(res)); logger.info("[C727 Vehicle] Out:%d", len(res))
