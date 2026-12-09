import sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'RTC'))
from controller import validate_targets,local_assets

class PermissionContract(unittest.TestCase):
    def setUp(self):
        self.base=np.zeros(83);self.mask=np.r_[np.ones(82,dtype=bool),False]
    def test_hold_and_supported_action(self):
        validate_targets(self.base,self.base,self.mask)
        target=self.base.copy();target[:20]=.5;validate_targets(self.base,target,self.mask)
    def test_locked_channel(self):
        t=self.base.copy();t[-1]=.2
        with self.assertRaises(ValueError):validate_targets(self.base,t,self.mask)
    def test_single_move(self):
        t=self.base.copy();t[0]=.6
        with self.assertRaises(ValueError):validate_targets(self.base,t,self.mask)
    def test_joint_support(self):
        t=self.base.copy();t[:21]=.2
        with self.assertRaises(ValueError):validate_targets(self.base,t,self.mask)
    def test_nonfinite_and_bounds(self):
        for v in [float('nan'),float('inf'),-.1,1.1]:
            t=self.base.copy();t[0]=v
            with self.assertRaises(ValueError):validate_targets(self.base,t,self.mask)
    def test_permission_count(self):
        with self.assertRaises(ValueError):validate_targets(self.base,self.base,np.ones(83,dtype=bool))
    def test_private_assets_cannot_be_staged_in_release(self):
        with self.assertRaises(ValueError):local_assets(Path(__file__).resolve().parents[1]/'private.json')

if __name__=='__main__':unittest.main()
