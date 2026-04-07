"""Ford C727 — Harmonized Repair Event table."""
import logging, hashlib
import pandas as pd
from transforms.api import transform, Input, Output
logger = logging.getLogger(__name__)
C727_H = "/LG Energy Solution-33d359/[application] Agentic Claim Processing/Datasets/Customers/Ford/C727/Harmonized"
@transform.using(warranty_claim=Input(f"{C727_H}/Ford Warranty Claim_C727"),output=Output(f"{C727_H}/Ford Repair Event_C727"))
def compute(warranty_claim, output):
    df = warranty_claim.pandas()
    res = [{"repair_event_id":hashlib.md5(f"Ford|C727|{str(r.get('vin',''))}|{str(r.get('claim_id',''))}|{str(r.get('repair_date',''))}".encode()).hexdigest()[:16],"claim_id":str(r.get("claim_id","")),"vin":str(r.get("vin","")),"customer":"Ford","project":"C727","repair_date":str(r.get("repair_date","")),"mileage":str(r.get("mileage","")),"dealer_code":str(r.get("dealer_code","")),"dealer_name":str(r.get("dealer_name","")),"dealer_country":str(r.get("dealer_country","")),"customer_complaint":str(r.get("customer_complaint","")),"technician_comment":str(r.get("technician_comment","")),"wcc":str(r.get("wcc",""))} for _,r in df.iterrows()]
    output.write_table(pd.DataFrame(res)); logger.info("[C727 Repair] Out:%d", len(res))
