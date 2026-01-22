import yaml
import cv2
import numpy as np

def load_roi(path):
    with open(path) as f:
        data = yaml.safe_load(f)
    return np.array(data["roi"], np.int32)

def inside_roi(box, roi):
    x1,y1,x2,y2 = box
    cx = int((x1+x2)/2)
    cy = int((y1+y2)/2)
    return cv2.pointPolygonTest(roi, (cx,cy), False) >= 0
