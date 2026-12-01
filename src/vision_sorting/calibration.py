import cv2,numpy as np
class PlanarCalibrator:
    def __init__(self,image_points,world_points):
        ip=np.asarray(image_points,np.float32); wp=np.asarray(world_points,np.float32)
        if ip.shape!=(4,2) or wp.shape!=(4,2): raise ValueError("four 2D point pairs required")
        self.H,_=cv2.findHomography(ip,wp,0); self.ip=ip; self.wp=wp
        if self.H is None: raise ValueError("homography failed")
    @classmethod
    def demo(cls,width=960,height=640): return cls([(75,65),(885,65),(885,575),(75,575)],[(0,0),(600,0),(600,380),(0,380)])
    def image_to_world(self,p):
        a=np.array([[[float(p[0]),float(p[1])]]],np.float32); return tuple(float(x) for x in cv2.perspectiveTransform(a,self.H)[0,0])
    def reprojection_rmse(self):
        e=[np.sum((np.array(self.image_to_world(a))-b)**2) for a,b in zip(self.ip,self.wp)]; return float(np.sqrt(np.mean(e)))
