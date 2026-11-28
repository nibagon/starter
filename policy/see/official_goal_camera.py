"""Identify the goal wrist viewpoint from corresponding tabletop texture."""
import cv2
import numpy as np

from .official_fixture import Camera

# Optical frames in robot base from the two published goal capture routines.
# The original regular capture calibration is supplied by the existing weights.
HOME = np.array([[-.01289933,-.92071010,-.39003399,.63639281],
                 [-.99991452,.01271067,.00306483,-.05367339],
                 [.00213577,.39004018,-.92079536,.46303467],[0,0,0,1]])
STACK = np.array([[.8510319,-.4662058,.2416545,.6311295],
                  [-.4583527,-.8840606,-.0913761,.009945],
                  [.2562373,-.0329991,-.9660505,.5991076],[0,0,0,1]])


def choose_goal_camera(live, goal, live_camera, legacy, fixture):
    # Both pictures show the same table. Project the same metric samples into
    # each image, excluding the image border.
    x, y = np.meshgrid(np.arange(.16,1.01,.006),np.arange(-.65,.49,.006))
    xy = np.column_stack((x.ravel(),y.ravel()))
    points = np.column_stack((xy,np.full(len(xy),fixture.table)))
    def sample(image, camera):
        uv = camera.pixels(points).astype(np.float32)
        valid = ((uv[:,0]>4)&(uv[:,0]<635)&(uv[:,1]>4)&(uv[:,1]<355))
        pixels = cv2.remap(image,uv[:,0,None],uv[:,1,None],cv2.INTER_LINEAR)[:,0]
        return pixels.astype(np.float32), valid
    reference, visible = sample(live,live_camera)
    choices = {"home":Camera(HOME,legacy.K),"legacy":legacy,"legacy_stack":Camera(STACK,legacy.K)}
    errors = {}
    for label, camera in choices.items():
        pixels, valid = sample(goal,camera)
        # A part or fixture standing above the table violates the planar model.
        # Trimming the largest residuals rejects those samples and cast shadows.
        residual = np.mean(np.abs(pixels-reference),axis=1)[valid & visible]
        errors[label] = float(np.mean(np.minimum(residual,28))) if residual.size>=64 else 255.
    label = min(errors,key=errors.get)
    return choices[label], label, errors
