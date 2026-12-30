"""Create aggregate figures and local trajectory video / 图表与本地轨迹视频。"""
import argparse,json
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.datasets import vod

def run(vod_output,summary,out,report,max_frames=None):
    if out.exists() or (report/"results.pdf").exists():
        raise FileExistsError("Existing assets are protected / 已有可视化受保护")
    out.mkdir(parents=True)
    report.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(summary)
    fig,axs=plt.subplots(1,2,figsize=(10,3.7))
    for mode,label in [("A_open","MCTrack"),("C2_cl","IRLS"),("T3b_rad","Radial"),("T3b_full","Full")]:
        a=df[df["mode"]==mode]
        axs[0].plot([0,1,5],a.rmse,"o-",label=label)
        axs[1].plot([0,1,5],a.coverage95,"o-",label=label)
    axs[0].set_ylabel("Velocity RMSE (m/s)")
    axs[1].set_ylabel("Empirical 95% ellipse coverage")
    axs[1].axhline(.95,color="gray",ls="--")
    for ax in axs:ax.set_xlabel("Injected Doppler contamination (%)");ax.grid(alpha=.2)
    axs[0].legend();fig.tight_layout();fig.savefig(report/"results.pdf");plt.close(fig)
    root=vod.get_vod_root()
    video=cv2.VideoWriter(str(out/"vod_comparison.mp4"),cv2.VideoWriter_fourcc(*"mp4v"),10,(1440,650))
    if not video.isOpened():raise RuntimeError("Video writer")
    modes=["A_open","C2_cl","T3b_full"]
    frames=0
    for scene in [0,8,12,18]:
        if max_frames is not None and frames>=max_frames:break
        records={m:json.loads((vod_output/"smurf"/m/f"{scene:04d}.json").read_text()) for m in modes}
        for fid in records[modes[0]]:
            if max_frames is not None and frames>=max_frames:break
            T=vod.load_pose_odom_to_cam(root,fid)
            origin=T[:2,3]
            gt=[]
            for row in (root/"label_2_with_track_ids/label_2"/f"{fid}.txt").read_text().splitlines():
                r=row.split()
                if r and r[0]=="Car":gt.append(vod.make_box(fid,T,*map(float,r[8:15])).center_odom[:2])
            img=np.full((650,1440,3),22,np.uint8)
            for col,m in enumerate(modes):
                def pix(p):return tuple(np.array([col*480+240,520])-np.array([(p[1]-origin[1])*7,(p[0]-origin[0])*7]).astype(int))
                cv2.putText(img,m,(col*480+20,30),0,.7,(255,255,255),1)
                for p in gt:
                    v=pix(p)
                    if col*480<v[0]<(col+1)*480 and 50<v[1]<620:cv2.rectangle(img,(v[0]-5,v[1]-5),(v[0]+5,v[1]+5),(160,160,160),1)
                for r in records[m][fid]:
                    p=np.array(r["x"][:2]); v=pix(p)
                    if col*480<v[0]<(col+1)*480 and 50<v[1]<620:
                        cv2.circle(img,v,4,(60,220,250),-1)
                        cv2.arrowedLine(img,v,pix(p+np.array(r["x"][2:])*1.0),(100,220,100),1)
                        cv2.putText(img,str(r["id"]),v,0,.35,(255,255,255),1)
            cv2.putText(img,f"VoD {scene:02d}/{fid} | gray=GT position | yellow=track | green=velocity x 1s | odometry XY",(15,640),0,.5,(255,255,255),1)
            video.write(img);frames+=1
            if frames==300:cv2.imwrite(str(out/"vod_preview.jpg"),img)
    video.release()
    (out/"video_manifest.json").write_text(json.dumps(dict(frames=frames,fps=10,scope="prefix" if max_frames else "full"),indent=2))

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--vod-output",type=Path,default=Path("outputs/delivery/vod/clean"))
    ap.add_argument("--summary",type=Path,default=Path("results/vod_summary.csv"))
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--figure-output",type=Path,required=True)
    ap.add_argument("--max-frames",type=int)
    args=ap.parse_args()
    if args.max_frames is not None and args.max_frames<1:ap.error("max-frames must be positive")
    run(args.vod_output,args.summary,args.output,args.figure_output,args.max_frames)
