"""SJTU external-data reader / SJTU 外置数据读取。"""
from pathlib import Path
import json
import os
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from .sjtu import parse_pcd_fast

LIDARS = ("LidarInnoRight", "LidarInnoLeft", "LidarInnoFront")
CAMERAS = {"120fl": "Cam120FrontLeft", "120fr": "Cam120FrontRight"}

def transform(entry):
    e = entry["extrinsic_param"]
    return Rotation.from_rotvec(e["rotation"]).as_matrix(), np.array(e["translation"])

class Stream:
    def __init__(self, files, kind):
        self.files = sorted(files)
        if not self.files:
            raise FileNotFoundError(kind)
        self.times = np.array([float(p.stem.split("_")[0]) * (1e-6 if kind == "camera" else 1.) for p in self.files])
    def nearest(self, t, tolerance):
        j = int(np.argmin(abs(self.times-t)))
        return (self.files[j], float(self.times[j]-t)) if abs(self.times[j]-t) <= tolerance else (None, None)

class Multimodal:
    def __init__(self, lidar_mapping=LIDARS):
        self.root = Path(os.environ["SJTU_DATA_ROOT"])
        c = json.loads((self.root/"calibration.json").read_text())
        self.cal = {e["name"]: e for k in ("camera", "lidar") for e in c[k]}
        self.lidar_mapping = tuple(lidar_mapping)
        if len(self.lidar_mapping) != 3 or set(self.lidar_mapping) != set(LIDARS):
            raise ValueError("Expected three distinct Inno names / 需要三个不同的 Inno 名称")
        self.lidar = [Stream((self.root/"20241205_lidar_pcd"/"20241205"/f"lidar{i}").glob("*.pcd"), "lidar") for i in range(3)]
        self.camera = {k: Stream((self.root/"20241205_original_image"/k).rglob("*.yuv"), "camera") for k in CAMERAS}
    def project(self, xyz, key):
        entry = self.cal[CAMERAS[key]]
        R, t = transform(entry)
        q = (np.asarray(xyz)-t)@R
        K = np.array(entry["intrinsic_param"]["camera_matrix"])
        K[:2] *= .25
        D = np.array(entry["intrinsic_param"]["distortion_coeffcients"])
        uv = np.full((len(q),2),np.nan)
        mask = q[:,2] > .3
        if mask.any():
            uv[mask] = cv2.fisheye.projectPoints(q[mask].reshape(-1,1,3), np.zeros(3), np.zeros(3), K, D)[0][:,0]
        return uv
    def read(self, ts):
        clouds, images, offsets = [], {}, {}
        for i,s in enumerate(self.lidar):
            path, offset = s.nearest(ts,.06)
            offsets[f"lidar{i}"] = offset
            if path:
                fields,a = parse_pcd_fast(path)
                p = a[:,[fields.index(k) for k in ("x","y","z")]]
                R,t = transform(self.cal[self.lidar_mapping[i]])
                clouds.append(p@R.T+t)
        for key,s in self.camera.items():
            path, offset = s.nearest(ts,.04)
            offsets[key] = offset
            if path:
                a = np.fromfile(path,np.uint8)
                if a.size != 2160*3840*2:
                    raise ValueError("Unexpected UYVY size / 图像长度异常")
                images[key] = cv2.resize(cv2.cvtColor(a.reshape(2160,3840,2),cv2.COLOR_YUV2BGR_UYVY),(960,540))
        return np.vstack(clouds) if clouds else np.empty((0,3)), images, offsets

def appearance(reader, xyz, images):
    """Projected LiDAR support samples HSV. No semantic labels / 无语义分类。"""
    descriptors = {}
    for key,img in images.items():
        uv = reader.project(xyz,key)
        ok = np.isfinite(uv).all(axis=1)&(uv[:,0]>=3)&(uv[:,0]<957)&(uv[:,1]>=3)&(uv[:,1]<537)
        pixels = uv[ok].astype(int)
        if len(pixels) < 5:
            continue
        hsv = cv2.cvtColor(img,cv2.COLOR_BGR2HSV)
        vals = hsv[pixels[:,1],pixels[:,0]]
        hist,_,_ = np.histogram2d(vals[:,0],vals[:,1],bins=(12,4),range=((0,180),(0,256)))
        hist = hist.ravel()+1e-6
        descriptors[key] = hist/hist.sum()
    return descriptors

def appearance_distance(a,b):
    costs = [float(np.sqrt(np.maximum(0,1-np.sqrt(a[k]*b[k]).sum()))) for k in a.keys()&b.keys()]
    return min(costs) if costs else 0.
