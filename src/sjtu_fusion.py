"""Actual LiDAR/radar/camera association fusion / 实际异构关联融合演示。
All output is local. No ground truth, semantic claims or accuracy claim.
"""
import argparse,json
from pathlib import Path
from time import perf_counter
import cv2
import numpy as np
import yaml
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import DBSCAN
from src.datasets.sjtu import frames
from src.datasets.multimodal import Multimodal,appearance,appearance_distance
from src.fusion.update import doppler_step_with_cov

def detections(points,reader,images,cfg):
    p=points[np.isfinite(points).all(axis=1)]
    p=p[(p[:,2]>.25)&(p[:,2]<2.8)&(np.linalg.norm(p[:,:2],axis=1)>2)&(np.linalg.norm(p[:,:2],axis=1)<35)]
    if not len(p):return []
    _,idx=np.unique(np.floor(p/cfg["voxel"]).astype(int),axis=0,return_index=True)
    p=p[idx]
    labels=DBSCAN(eps=cfg["cluster_eps"],min_samples=cfg["cluster_min"]).fit_predict(p[:,:2])
    out=[]
    for lab in sorted(set(labels)-{-1}):
        q=p[labels==lab]; extent=np.ptp(q[:,:2],axis=0)
        if extent.max()>8 or len(q)<cfg["cluster_min"]:continue
        out.append(dict(center=np.median(q[:,:2],axis=0),points=q,
                        lo=q[:,:2].min(axis=0)-.3,hi=q[:,:2].max(axis=0)+.3,
                        appearance=appearance(reader,q,images)))
    return out

class Tracker:
    def __init__(self,mode,cfg,fusion):
        self.mode,self.cfg,self.fusion=mode,cfg,fusion
        self.tracks={}; self.nextid=0
        self.camera_comparisons=0;self.camera_assignment_changes=0;self.radar_updates=0
    def step(self,ds,radar,dt,speed,frame):
        F=np.eye(4);F[:2,2:]=np.eye(2)*dt
        for t in self.tracks.values():
            t["x"]=F@t["x"]; t["x"][0]-=speed*dt
            t["P"]=F@t["P"]@F.T+np.diag([.02,.02,.2,.2])*dt
            t["miss"]+=1
        ids=list(self.tracks); pairs=[]
        if ids and ds:
            dist=np.array([[np.linalg.norm(self.tracks[k]["x"][:2]-d["center"]) for d in ds] for k in ids])
            cost=dist.copy()
            if self.mode=="LRC":
                for i,k in enumerate(ids):
                    for j,d in enumerate(ds):
                        if self.tracks[k]["appearance"].keys()&d["appearance"].keys():
                            self.camera_comparisons+=1
                            cost[i,j]+=self.cfg["appearance_weight"]*appearance_distance(self.tracks[k]["appearance"],d["appearance"])
            cost[dist>self.cfg["association_gate"]]=1e5
            a,b=linear_sum_assignment(cost)
            pairs=[(ids[i],j) for i,j in zip(a,b) if cost[i,j]<1e4]
            geom=dist.copy();geom[dist>self.cfg["association_gate"]]=1e5
            ga,gb=linear_sum_assignment(geom)
            gp={(ids[i],j) for i,j in zip(ga,gb) if geom[i,j]<1e4}
            self.camera_assignment_changes+=len(set(pairs)-gp)
        used=set()
        for k,j in pairs:
            t=self.tracks[k];d=ds[j];used.add(j)
            H=np.eye(4)[:2]; R=np.eye(2)*self.cfg["lidar_sigma"]**2
            K=t["P"]@H.T@np.linalg.inv(H@t["P"]@H.T+R)
            t["x"]+=K@(d["center"]-H@t["x"])
            I=np.eye(4)-K@H
            t["P"]=I@t["P"]@I.T+K@R@K.T
            t["miss"]=0;t["age"]+=1;t["appearance"]=d["appearance"]
            t["status"]="lidar"
            if self.mode!="L":
                mask=(radar[:,0]>=d["lo"][0])&(radar[:,0]<=d["hi"][0])&(radar[:,1]>=d["lo"][1])&(radar[:,1]<=d["hi"][1])&(radar[:,2]>.1)&(radar[:,2]<3)
                a=radar[mask]
                if len(a):
                    phi=np.arctan2(a[:,4],a[:,3])
                    dop=a[:,5]+speed*a[:,3]
                    # Conservative object angular diameter / 目标角跨度。
                    width=min(3.,2*np.arctan2(np.linalg.norm(d["hi"]-d["lo"]),max(1.,np.linalg.norm(d["center"]))))
                    t["x"],t["P"],t["status"]=doppler_step_with_cov("T3b_full",t["x"],t["P"],phi,dop,width,np.random.default_rng([20261226,frame,j]),self.fusion)
                    self.radar_updates+=1
        for j,d in enumerate(ds):
            if j not in used:
                self.tracks[self.nextid]=dict(x=np.r_[d["center"],0.,0.],P=np.diag([.1,.1,4.,4.]),age=1,miss=0,appearance=d["appearance"],status="birth")
                self.nextid+=1
        self.tracks={k:t for k,t in self.tracks.items() if t["miss"]<=self.cfg["max_gap"]}
        return {k:t for k,t in self.tracks.items() if t["miss"]==0 and t["age"]>=2}

def run(out,limit=None):
    if out.exists():raise FileExistsError("Output exists / 输出已存在")
    out.mkdir(parents=True)
    cfg=yaml.safe_load(Path("configs/sjtu.yaml").read_text(encoding="utf-8"))
    fusion=yaml.safe_load(Path("configs/vod.yaml").read_text(encoding="utf-8"))["fusion"]
    reader=Multimodal(cfg["lidar_mapping"])
    modes={m:Tracker(m,cfg,fusion) for m in ["L","LR","LRC"]}
    writer=cv2.VideoWriter(str(out/"fusion_local.mp4"),cv2.VideoWriter_fourcc(*"mp4v"),5,(1440,810))
    if not writer.isOpened():raise RuntimeError("Video encoder unavailable")
    records=[];start=perf_counter();prev=None
    try:
        for i,(ts,speed,radar) in enumerate(frames(cfg["stride"])):
            if limit is not None and i>=limit:break
            p,images,offsets=reader.read(ts);ds=detections(p,reader,images,cfg)
            dt=.2 if prev is None else ts-prev;prev=ts
            snapshots={m:t.step(ds,radar,dt,float(speed or 0),i) for m,t in modes.items()}
            records.append(dict(frame=i,time=ts,gnss_valid=speed is not None,offsets=offsets,clusters=len(ds),
                camera_clusters=sum(bool(d["appearance"]) for d in ds),
                states={m:{str(k):t["x"].tolist() for k,t in tracks.items()} for m,tracks in snapshots.items()}))
            canvas=np.full((810,1440,3),24,np.uint8)
            for j,key in enumerate(["120fl","120fr"]):
                if key in images:
                    v=images[key].copy()
                    # Privacy-preserving preview. Full-resolution raw images are never copied.
                    v=cv2.GaussianBlur(v,(31,31),0)
                    for d in ds:
                        uv=reader.project(np.c_[d["center"][None,:],np.ones(1)],key)[0]
                        if np.isfinite(uv).all() and 0<=uv[0]<960 and 0<=uv[1]<540:
                            cv2.circle(v,tuple(uv.astype(int)),5,(0,220,255),2)
                    canvas[:405,j*720:(j+1)*720]=cv2.resize(v,(720,405))
            for col,(mode,tracks) in enumerate(snapshots.items()):
                x0=col*480
                def pix(xy):return (int(x0+240-xy[1]*5),int(650-xy[0]*5))
                q=p[::20]
                for pt in q:
                    x,y=pix(pt[:2])
                    if x0<=x<x0+480 and 430<=y<790:canvas[y,x]=(65,65,65)
                for k,t in tracks.items():
                    pt=pix(t["x"][:2]);end=pix(t["x"][:2]+t["x"][2:]*2)
                    if not (x0+8<=pt[0]<x0+450 and 445<=pt[1]<775):
                        continue
                    cv2.circle(canvas,pt,4,(50,210,250),-1)
                    cv2.arrowedLine(canvas,pt,end,(100,240,100),1)
                    cv2.putText(canvas,str(k),pt,0,.35,(255,255,255),1)
                cv2.putText(canvas,mode+" | clusters (no semantic labels)",(x0+10,425),0,.45,(255,255,255),1)
            canvas[785:]=24
            cv2.putText(canvas,f"t={ts-records[0]['time']:.1f}s | 8 radar + 3 lidar + 2 cameras | GNSS {'valid' if speed is not None else 'missing'}",(15,800),0,.55,(255,255,255),1)
            writer.write(canvas)
            if i in [0,100,250]:cv2.imwrite(str(out/f"preview_{i}.jpg"),canvas)
            if i%40==0:
                (out/"progress.json").write_text(json.dumps(dict(frames=i+1,elapsed=perf_counter()-start)))
                print(i,flush=True)
    finally:writer.release()
    (out/"tracks.json").write_text(json.dumps(records))
    summary=dict(frames=len(records),elapsed_seconds=perf_counter()-start,
      settings=cfg,gnss_frames=sum(r["gnss_valid"] for r in records),
      camera_supported_clusters=sum(r["camera_clusters"] for r in records),
      mapping_status="projection-inspected; acquisition metadata unavailable",
      modes={m:dict(camera_comparisons=t.camera_comparisons,camera_assignment_changes=t.camera_assignment_changes,radar_updates=t.radar_updates,births=t.nextid) for m,t in modes.items()})
    (out/"summary.json").write_text(json.dumps(summary,indent=2))
    print(summary)
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--output",type=Path,required=True);ap.add_argument("--limit",type=int)
    a=ap.parse_args();run(a.output,a.limit)


