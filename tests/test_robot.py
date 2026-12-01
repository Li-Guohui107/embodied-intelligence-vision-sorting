import numpy as np
from vision_sorting.robot import Planar2LinkArm
def test_ik():
 a=Planar2LinkArm(); q=a.inverse((300,100)); assert np.allclose(a.forward(q),(300,100),atol=1e-6)
