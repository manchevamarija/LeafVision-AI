import numpy as np
import cv2 as cv

cv.setNumThreads(1)
def component(mask):
    contours=cv.findContours(mask.astype('uint8'),cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]
    result=np.zeros(mask.shape,np.uint8)
    if contours:
        cv.drawContours(result,[max(contours,key=cv.contourArea)],-1,1,-1)
    return result.astype(bool)
def analyse(rgb):
    smooth=cv.GaussianBlur(rgb,(5,5),0)
    hsv=cv.cvtColor(smooth,cv.COLOR_RGB2HSV)
    h,s,v=cv.split(hsv)
    lab=cv.cvtColor(smooth,cv.COLOR_RGB2LAB).astype(float)
    ab=lab[:,:,1:]
    # Flatten each strip into (a,b) pairs so the sides can have different lengths.
    border=np.concatenate([ab[:5].reshape(-1,2),ab[-5:].reshape(-1,2),ab[:,:5].reshape(-1,2),ab[:,-5:].reshape(-1,2)])
    distance=np.linalg.norm(ab-np.median(border,axis=0),axis=2)
    score=np.clip(distance*4,0,255).astype('uint8')
    t,_=cv.threshold(score,0,255,cv.THRESH_OTSU)
    kernel=cv.getStructuringElement(cv.MORPH_ELLIPSE,(7,7))
    def clean(m):
        return component(cv.morphologyEx(m.astype('uint8'),cv.MORPH_CLOSE,kernel))
    baseline=clean(s>60)
    leaf=clean(score>max(24,t*.65))
    # The suspect mask is a heuristic only and does not handle hue wrap-around near 170–179.
    suspect=leaf & (h<=32) & (s>65) & (v>30)
    suspect=cv.morphologyEx(suspect.astype('uint8'),cv.MORPH_OPEN,np.ones((3,3),np.uint8)).astype(bool)
    return baseline,leaf,suspect
