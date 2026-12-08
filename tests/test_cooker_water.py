"""Conservation and obstruction checks for the cup discharge independent of arm control."""
import unittest
from types import SimpleNamespace

try:
    import numpy as np
    from embodied.cooker_water import Pour
except ImportError as exc:
    raise unittest.SkipTest(str(exc)) from exc


class WaterChecks(unittest.TestCase):
    def discharge(self, x, closed=False, tilted=True,tray_x=None):
        angle=np.deg2rad(86 if tilted else 0)
        cup_basis=np.array([[np.cos(angle),0,np.sin(angle)],[0,1,0],[-np.sin(angle),0,np.cos(angle)]])
        def body(p,r):
            return SimpleNamespace(xpos=np.array(p),xmat=r.ravel())
        bodies={'cup':body([x,0,.17],cup_basis),'cooker':body([0,0,0],np.eye(3)),
                'lid':body([0 if closed else .3,0,.056],np.eye(3))}
        d=SimpleNamespace(body=bodies.__getitem__,time=0.)
        if tray_x is not None:bodies['tray']=body([tray_x,0,0],np.eye(3))
        water=Pour(removable_tray=tray_x is not None)
        first_flight=first_pan=None
        for _ in range(450):
            d.time+=.012
            water.step(d,.012)
            if water.air and first_flight is None:first_flight=d.time
            if water.pan>0 and first_pan is None:first_pan=d.time
        total=water.cup+water.pan+water.spill+sum(r[2] for r in water.air)+sum(v for _,v in water.film)
        self.assertAlmostEqual(total,55,places=7)
        return water,first_flight,first_pan

    def test_upright_cup_retains_charge(self):
        water,_,_=self.discharge(0,tilted=False)
        self.assertEqual(water.cup,55)
        self.assertEqual(water.pan,0)

    def test_removed_tray_exposes_pan_but_does_not_collect_a_miss(self):
        opened,_,_=self.discharge(-.08,tray_x=.25)
        self.assertGreater(opened.open_pan_ml,25)
        self.assertAlmostEqual(opened.open_pan_ml,opened.pan)
        self.assertEqual(opened.tray_hits,0)
        self.assertEqual(opened.captured_via_hole,0)
        missed,_,_=self.discharge(.22,tray_x=-.25)
        self.assertEqual(missed.open_pan_ml,0)
        self.assertGreater(missed.spill,20)

    def test_stream_has_flight_time_and_can_miss_or_hit_cover(self):
        water,depart,arrive=self.discharge(-.08)
        self.assertGreater(water.pan,20)
        self.assertGreater(arrive,depart)
        missed,_,_=self.discharge(.22)
        self.assertEqual(missed.pan,0)
        self.assertGreater(missed.spill,20)
        covered,_,_=self.discharge(-.08,closed=True)
        self.assertGreater(covered.stopped_by_lid,20)
        self.assertEqual(covered.pan,0)
