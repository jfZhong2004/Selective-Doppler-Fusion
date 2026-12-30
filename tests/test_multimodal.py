"""Fusion input and contribution tests / 多模态输入与贡献测试。"""
from pathlib import Path
import numpy as np
from src.datasets.multimodal import Stream,appearance_distance
from src.sjtu_fusion import Tracker

def test_timestamp_units_and_tolerance():
    s=Stream([Path('1733386108348355_120fl.yuv')],'camera')
    assert abs(s.times[0]-1733386108.348355)<1e-6
    assert s.nearest(s.times[0]+.1,.04)==(None,None)

def test_appearance_changes_ambiguous_assignment():
    cfg=dict(appearance_weight=.7,association_gate=2.,lidar_sigma=.25,max_gap=3)
    t=Tracker('LRC',cfg,{})
    a={'cam':np.array([1.,0.])};b={'cam':np.array([0.,1.])}
    for k,app in enumerate([a,b]):
        t.tracks[k]=dict(x=np.array([0.,k*.1,0.,0.]),P=np.eye(4),appearance=app,miss=0,age=2)
    ds=[dict(center=np.array([0.,0.]),appearance=b,lo=np.array([-1.,-1.]),hi=np.ones(2)),dict(center=np.array([0.,.1]),appearance=a,lo=-np.ones(2),hi=np.ones(2))]
    out=t.step(ds,np.empty((0,7)),.1,0.,0)
    assert t.camera_assignment_changes==2
    assert out[0]['appearance'] is a
    assert appearance_distance(a,a)==0

def test_lidar_only_does_not_read_doppler():
    cfg=dict(appearance_weight=.7,association_gate=2.,lidar_sigma=.25,max_gap=3)
    t=Tracker('L',cfg,{})
    d=dict(center=np.zeros(2),appearance={},lo=-np.ones(2),hi=np.ones(2))
    t.step([d],None,.1,0.,0)
    t.step([d],None,.1,0.,1)
    assert t.radar_updates==0
