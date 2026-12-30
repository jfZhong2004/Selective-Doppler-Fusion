"""Export aggregates to a fresh destination / 导出聚合结果到新目录。"""
import argparse,csv,json
from pathlib import Path

def summarize(root,out):
    if out.exists():raise FileExistsError(out)
    rows=[];payloads={}
    for condition in ["clean","outlier01","outlier05"]:
        p=root/condition
        manifest=json.loads((p/"manifest.json").read_text())
        if manifest.get("evaluation_scope")=="smoke":raise ValueError("Cannot summarize smoke / 不汇总冒烟输出")
        tracking=json.loads((p/"smurf/tracking.json").read_text())
        paired=json.loads((p/"smurf/paired.json").read_text())
        for mode,t in tracking.items():
            m=json.loads((p/"smurf"/mode/"metrics.json").read_text())
            rows.append(dict(condition=condition,mode=mode,n=m["n"],rmse=m["rmse"][0],radial_rmse=m["rmse"][1],tangent_rmse=m["rmse"][2],p95=m["p95"],max_error=m["maximum"],pred_xy=m["pred_xy"],coverage95=m["coverage95"],nees=m["nees"],mean_ms=m["mean_ms"],hota=100*t["HOTA"],mota=100*t["MOTA"],ids=t["IDSW"],paired_n=paired["all"][mode]["n"],paired_rmse=paired["all"][mode]["rmse"],paired_nll=paired["all"][mode]["nll"],paired_area=paired["all"][mode]["area"]))
        payloads[condition+"_paired.json"]=paired
        payloads[condition+"_manifest.json"]=manifest
    out.mkdir(parents=True)
    with (out/"vod_summary.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    for name,value in payloads.items():(out/name).write_text(json.dumps(value,indent=2))
    print(f"{len(rows)} rows / 行")
if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--input",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    args=ap.parse_args();summarize(args.input,args.output)
