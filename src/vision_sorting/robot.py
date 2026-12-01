import math,numpy as np
class Planar2LinkArm:
    def __init__(self,links_mm=(400.,360.)):
        self.l1,self.l2=map(float,links_mm)
        if min(self.l1,self.l2)<=0: raise ValueError("positive link lengths required")
    def inverse(self,xy,elbow="down"):
        x,y=map(float,xy); c=(x*x+y*y-self.l1**2-self.l2**2)/(2*self.l1*self.l2)
        if c < -1-1e-8 or c > 1+1e-8: raise ValueError(f"unreachable target {xy}")
        c=float(np.clip(c,-1,1)); s=1 if elbow=="down" else -1 if elbow=="up" else None
        if s is None: raise ValueError("elbow must be up/down")
        q2=math.atan2(s*math.sqrt(max(0,1-c*c)),c); q1=math.atan2(y,x)-math.atan2(self.l2*math.sin(q2),self.l1+self.l2*math.cos(q2))
        return [q1,q2]
    def forward(self,q):
        a,b=q; return [self.l1*math.cos(a)+self.l2*math.cos(a+b),self.l1*math.sin(a)+self.l2*math.sin(a+b)]
    def plan_task(self,t,approach=45.):
        x,y=t["pick_mm"]; u,v=t["place_mm"]; pts=[("approach",[x,y+approach]),("grasp",[x,y]),("lift",[x,y+approach]),("transfer",[u,v+approach]),("release",[u,v]),("retreat",[u,v+approach])]; out=[]
        for phase,p in pts:
            q=self.inverse(p); out.append({"phase":phase,"target_mm":[round(z,2) for z in p],"joint_angles_deg":[round(math.degrees(z),2) for z in q]})
        return out
