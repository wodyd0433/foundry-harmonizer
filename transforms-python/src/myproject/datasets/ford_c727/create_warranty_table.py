"""Ford C727 — Harmonized Warranty Claim table."""
import json, logging
import pandas as pd
from transforms.api import transform, Input, Output
logger = logging.getLogger(__name__)
C727_H = "/LG Energy Solution-33d359/[application] Agentic Claim Processing/Datasets/Customers/Ford/C727/Harmonized"
@transform.using(basic_info=Input("ri.foundry.main.dataset.be51093d-cbb6-4ed2-ae17-3fdc6be089c6"),cost_table=Input("ri.foundry.main.dataset.f9322af6-d801-4b35-9ee4-a519f5d2fc6e"),output=Output(f"{C727_H}/Ford Warranty Claim_C727"))
def compute(basic_info, cost_table, output):
    bi_df = basic_info.pandas(); ct_df = cost_table.pandas()
    logger.info("[C727 Warranty] BI:%d CT:%d", len(bi_df), len(ct_df))
    cl = {}
    for _, r in ct_df.iterrows():
        if str(r.get("Line_No","")).strip(): continue
        cid = str(r.get("Claim_ID","")).strip(); d = str(r.get("Data","")).strip(); v = str(r.get("Value","")).strip()
        cl.setdefault(cid, {})[d] = v
    res = []
    for _, r in bi_df.iterrows():
        ck = str(r.get("Claim_Key","")).strip(); c = cl.get(ck, {})
        res.append({"claim_id":ck,"vin":str(r.get("VIN","")),"customer":"Ford","project":str(r.get("Project Name","C727")),"model_year":str(r.get("Model_Year","")),"repair_date":str(r.get("Repair_Date","")),"production_date":str(r.get("Production_Date","")),"mileage":str(r.get("Mileage","")),"warranty_start_date":str(r.get("Warranty_Start_Date","")),"dealer_code":str(r.get("Dealer_Code","")),"dealer_name":str(r.get("Dealer_Name","")),"dealer_country":str(r.get("Dealer_Country","")),"total_cost":c.get("Total Cost",""),"labor_cost":c.get("Total Labor Cost",""),"material_cost":c.get("Total Material Cost",""),"misc_cost":c.get("Misc Expense",""),"part_markup":c.get("Part Markup",""),"customer_complaint":str(r.get("Customer_Complaint","")),"technician_comment":str(r.get("Technician_Comment","")),"wcc":str(r.get("WCC","")),"is_battery_related":str(r.get("is_Battery_Related","")),"representative_dtc":str(r.get("Representative_DTC","")),"invoice_id":str(r.get("Invoice_ID","")),"invoice_date":str(r.get("Invoice_Date",""))})
    output.write_table(pd.DataFrame(res)); logger.info("[C727 Warranty] Out:%d", len(res))
