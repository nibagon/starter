"""Optional paired-mask observer and its image-based geometry refinements."""
import hashlib
import cv2
import numpy as np

from . import official_occluded_source, official_source_shapes, official_pocket_source
from . import official_nut_states, official_missing_nut, official_side_source
from .official_side_geometry import registered


class DenseMasks:
    def __init__(self,path):
        expected="543786979f17eefc19e0dca0d4678b275ea26c5e4625affbc8b6eb3f8d281abe"
        if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
            raise ValueError("Dense part-mask weights failed their checksum")
        self.net=cv2.dnn.readNetFromONNX(str(path))

    def paired(self,image,reference,roi=None):
        bgr=image.astype(np.float32)
        features=np.concatenate([bgr/127.5-1,(bgr-reference)/127.5],axis=2)
        self.net.setInput(np.ascontiguousarray(features.transpose(2,0,1)[None]))
        labels=self.net.forward()[0].argmax(0).astype(np.uint8)
        return labels if roi is None else np.where(roi,labels,0).astype(np.uint8)

    def predict(self,image,roi=None):
        return self.paired(image,image,roi)


def install(vision,path):
    vision.masks=DenseMasks(path)
    official_occluded_source.install(vision,requested_only=True)
    official_source_shapes.install(vision,requested_only=True)
    official_pocket_source.install(vision)
    official_nut_states.install(vision)
    official_missing_nut.install(vision)
    official_side_source.install(vision)


def cameras(vision,images,pose,wrist):
    quality={}
    coarse,refined=registered(vision.fixture,images,pose,wrist,outline=True,quality=quality)
    vision.survey_side_quality=quality
    return [fine if fine is not None else initial for initial,fine in zip(coarse,refined)]
