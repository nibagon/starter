"""Lightweight OpenCV pixel classifier for grey fastener proposals in the public cell."""
from pathlib import Path
import cv2
import numpy as np


def descriptors(im):
    small=cv2.cvtColor(im,cv2.COLOR_BGR2LAB)
    hsv=cv2.cvtColor(im,cv2.COLOR_BGR2HSV)
    gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    edge=cv2.convertScaleAbs(cv2.Laplacian(gray,cv2.CV_16S))
    channels=[im,small,hsv[:,:,1:],edge[:,:,None]]
    for k in (3,9,23):
        smooth=cv2.blur(small,(k,k))
        diff=cv2.absdiff(small,smooth)
        channels.extend((smooth,diff,cv2.blur(edge,(k,k))[:,:,None]))
    return np.concatenate(channels,axis=2)


class PartMasks:
    def __init__(self,path):
        self.model=cv2.ml.RTrees_load(str(path))

    def predict(self,im,roi=None):
        features=descriptors(im)
        if roi is None:
            roi=np.ones(im.shape[:2],np.uint8)
        output=np.zeros(im.shape[:2],np.uint8)
        pixels=features[roi!=0].astype("float32")
        if len(pixels):
            _,labels=self.model.predict(pixels)
            output[roi!=0]=labels.ravel().astype("uint8")
        return output


def components(mask):
    binary=np.uint8(mask>0)
    binary=cv2.morphologyEx(binary,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3)))
    n,lab,stats,centres=cv2.connectedComponentsWithStats(binary)
    out=[]
    for i in range(1,n):
        x,y,w,h,area=stats[i]
        if area<9 or area>10000 or min(w,h)<2:
            continue
        local=np.uint8(lab[y:y+h,x:x+w]==i)
        contour=max(cv2.findContours(local,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0],key=cv2.contourArea)[:,0]+[x,y]
        votes=np.bincount(mask[y:y+h,x:x+w][local!=0],minlength=4)[1:]
        out.append(dict(uv=centres[i],box=np.array([x,y,x+w,y+h]),area=int(area),contour=contour,
                        vote=votes/max(1,votes.sum())))
    return out
