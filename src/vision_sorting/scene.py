import cv2,numpy as np
COLORS={"red":(35,35,225),"green":(45,175,55),"blue":(220,95,35),"yellow":(25,220,230)}
def make_demo_scene(width=960,height=640,seed=13):
    rng=np.random.default_rng(seed); im=np.full((height,width,3),(226,222,211),np.uint8)
    cv2.rectangle(im,(75,65),(885,575),(195,190,178),5)
    for _ in range(1600):
        x,y=int(rng.integers(80,880)),int(rng.integers(70,570))
        im[y,x]=np.clip(im[y,x].astype(int)+int(rng.integers(-5,6)),0,255)
    objs=[("red",(205,185),31),("green",(390,155),27),("blue",(610,205),34),("yellow",(790,175),29),("blue",(270,410),26),("red",(510,430),30),("yellow",(710,420),32),("green",(820,490),24)]
    for n,c,r in objs:
        cv2.circle(im,c,r,COLORS[n],-1,cv2.LINE_AA); cv2.circle(im,(c[0]-8,c[1]-9),max(4,r//4),(245,245,245),-1,cv2.LINE_AA)
    return im
