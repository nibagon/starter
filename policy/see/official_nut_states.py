"""Test a flat support plane when an initial nut was fitted on edge."""
import os
import numpy as np
from . import official_perception as op
from .official_parts import pair_iou,shape,view_pixels

def install(vision):
    original=vision._fit_nut
    def adjusted(part,spec,cameras,edges,table,lists,recover=False):
        first=original(part,spec,cameras,edges,table,lists,recover=recover)
        if recover or abs(first["rot"][2,2])>.6 or sum(i>=0 for i in first["refs"])<2:return first
        flat=original(first|dict(rot=np.eye(3)),spec,cameras,edges,table,lists)
        pts,sections=shape(spec)
        def support(p):
            xyz=pts@p["rot"].T+p["pos"]
            return np.asarray([pair_iou(view_pixels(cam,xyz),sections,stream[i])
                               for cam,stream,i in zip(cameras,lists,p["refs"]) if i>=0])
        a,b=support(first),support(flat)
        delta=b-a
        accept=(len(delta)>=2 and delta.mean()>.045 and delta.min()>-.10 and
                flat.get("edge_quality",0.)>first.get("edge_quality",0.)-.04)
        if os.environ.get("RCSEE_DIAG_NUT"):
            print("support state",part["catalogue"],np.round(a,2),np.round(b,2),
                  round(first.get("edge_quality",0.),2),round(flat.get("edge_quality",0.),2),accept,flush=True)
        return flat if accept else first
    vision._fit_nut=adjusted
