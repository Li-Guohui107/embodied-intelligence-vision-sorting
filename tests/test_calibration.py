import numpy as np
from vision_sorting.calibration import PlanarCalibrator
def test_map():
 c=PlanarCalibrator.demo(); assert np.allclose(c.image_to_world((75,65)),(0,0),atol=1e-3)
