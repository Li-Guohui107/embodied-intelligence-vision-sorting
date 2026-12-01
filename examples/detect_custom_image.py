import argparse,cv2
from vision_sorting.perception import ColorObjectDetector
p=argparse.ArgumentParser(); p.add_argument("image"); a=p.parse_args(); im=cv2.imread(a.image)
if im is None: raise SystemExit("Cannot load image")
d,_=ColorObjectDetector().detect(im)
for x in d: print(x.to_dict())
cv2.imwrite("detection_custom.png",ColorObjectDetector().annotate(im,d))
print("Calibrate your own table before robot use.")
