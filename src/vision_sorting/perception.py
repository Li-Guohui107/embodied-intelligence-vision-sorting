from dataclasses import dataclass,asdict
import cv2,numpy as np
R={"r1":((0,95,70),(10,255,255),"red"),"r2":((170,95,70),(179,255,255),"red"),"g":((36,65,55),(88,255,255),"green"),"b":((92,65,50),(132,255,255),"blue"),"y":((18,85,75),(36,255,255),"yellow")}
@dataclass
class Detection:
    label:str; center_px:tuple; area_px:float; bbox:tuple; score:float
    def to_dict(self):
        d=asdict(self); d["center_px"]=list(self.center_px); d["bbox"]=list(self.bbox); return d
class ColorObjectDetector:
    def __init__(self,min_area=450,blur_kernel=5): self.min_area=float(min_area); self.blur_kernel=int(blur_kernel)
    def detect(self,image):
        if image is None or image.ndim!=3 or image.shape[2]!=3: raise ValueError("Expected BGR image")
        hsv=cv2.GaussianBlur(cv2.cvtColor(image,cv2.COLOR_BGR2HSV),(self.blur_kernel,self.blur_kernel),0); ds=[]; masks={}; k=np.ones((5,5),np.uint8)
        for key,(lo,hi,label) in R.items():
            m=cv2.inRange(hsv,np.array(lo,np.uint8),np.array(hi,np.uint8)); m=cv2.morphologyEx(m,cv2.MORPH_OPEN,k); m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,k); masks[key]=m
            cs,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            for c in cs:
                area=cv2.contourArea(c)
                if area<self.min_area: continue
                M=cv2.moments(c)
                if M["m00"]==0: continue
                cx,cy=int(M["m10"]/M["m00"]),int(M["m01"]/M["m00"]); x,y,w,h=cv2.boundingRect(c)
                circ=4*np.pi*area/max(cv2.arcLength(c,True)**2,1e-6)
                ds.append(Detection(label,(cx,cy),float(area),(x,y,w,h),float(np.clip(.65+.25*min(circ,1),0,.99))))
        ds.sort(key=lambda d:-d.area_px); unique=[]
        for d in ds:
            if not any(d.label==o.label and np.linalg.norm(np.array(d.center_px)-o.center_px)<12 for o in unique): unique.append(d)
        unique.sort(key=lambda d:(d.label,d.center_px[1],d.center_px[0])); return unique,masks
    def annotate(self,image,detections):
        out=image.copy(); cols={"red":(20,20,240),"green":(20,180,30),"blue":(230,90,20),"yellow":(0,190,230)}
        for i,d in enumerate(detections,1):
            x,y,w,h=d.bbox; c=cols[d.label]; cv2.rectangle(out,(x,y),(x+w,y+h),c,2); cv2.circle(out,d.center_px,4,(0,0,0),-1); cv2.putText(out,f"{d.label} #{i}",(x,max(22,y-8)),cv2.FONT_HERSHEY_SIMPLEX,.55,c,2,cv2.LINE_AA)
        return out
