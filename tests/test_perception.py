from vision_sorting.scene import make_demo_scene
from vision_sorting.perception import ColorObjectDetector
def test_scene():
 d,_=ColorObjectDetector().detect(make_demo_scene())
 assert len(d)>=7 and {x.label for x in d}=={'red','green','blue','yellow'}
