"""Register projected planar boundaries against a calibrated wrist JPEG."""
import base64
import cv2
import numpy as np
from .official_parts import view_pixels


def bgr(image):
    if isinstance(image,np.ndarray):return image
    data=base64.b64decode(image) if isinstance(image,str) else image
    return cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)


def polygon_normals(apothem,normal_yaw,z,samples=12):
    yaw=normal_yaw+np.arange(6)*np.pi/3
    n=np.column_stack((np.cos(yaw),np.sin(yaw)))
    t=n[:,[1,0]]*[-1,1]
    along=np.linspace(-.84,.84,samples)*apothem/np.sqrt(3)
    xy=apothem*n[:,None,:]+t[:,None,:]*along[None,:,None]
    return np.c_[xy.reshape(-1,2),np.full(6*samples,z)],np.repeat(t,samples,axis=0)


def circle(radius,z,samples=72):
    a=2*np.pi*np.arange(samples)/samples
    return np.c_[radius*np.cos(a),radius*np.sin(a),np.full(samples,z)],np.c_[-np.sin(a),np.cos(a)]


class RimImage:
    def __init__(self,image):
        gray=cv2.GaussianBlur(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY),(3,3),.55)
        self.gx=cv2.Sobel(gray,cv2.CV_32F,1,0)
        self.gy=cv2.Sobel(gray,cv2.CV_32F,0,1)

    def scores(self,cam,points,tangent,centres):
        xyz=points[None]+np.pad(centres,((0,0),(0,1)))[:,None,:]
        pix=view_pixels(cam,xyz)
        dv=view_pixels(cam,xyz+np.pad(.001*tangent,((0,0),(0,1))))-pix
        normal=dv[:,:,[1,0]]*[1,-1]
        normal/=np.maximum(np.linalg.norm(normal,axis=-1,keepdims=True),1e-8)
        x,y=(pix[:,:,i].astype(np.float32) for i in (0,1))
        in_view=(x>1)&(x<638)&(y>1)&(y<358)
        edge=np.abs(cv2.remap(self.gx,x,y,cv2.INTER_LINEAR)*normal[:,:,0]+cv2.remap(self.gy,x,y,cv2.INTER_LINEAR)*normal[:,:,1])
        return np.minimum(edge,240)*in_view,in_view


def xy_grid(centre,step,n):
    v=np.arange(-n,n+1)*step
    return centre+np.stack(np.meshgrid(v,v),axis=-1).reshape(-1,2)

