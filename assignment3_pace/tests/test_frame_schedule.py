import unittest
from driving import FrameScheduledDriver


class FakeDriver:
    def __init__(self):self.samples=[]
    def control(self,rgb,speed,steering,dt):
        self.samples.append((rgb,speed,steering,dt));return [float(rgb),speed]


class FrameScheduleTests(unittest.TestCase):
    def test_50hz_inputs_use_latest_frame_at_25hz_and_reply_to_every_frame(self):
        fake=FakeDriver();d=FrameScheduledDriver(fake)
        replies=[d.control(i,20.,0.,dt=.02) for i in range(7)]
        self.assertEqual([p[0] for p in fake.samples],[0,2,4,6])
        self.assertEqual([p[0] for p in replies],[0.,0.,2.,2.,4.,4.,6.])
        self.assertEqual([p[3] for p in fake.samples],[.02,.04,.04,.04])

    def test_elapsed_simulation_time_survives_irregular_arrivals(self):
        fake=FakeDriver();d=FrameScheduledDriver(fake)
        for i,dt in enumerate([.02,.03,.03,.02]):d.control(i,20.,0.,dt=dt)
        self.assertEqual([p[0] for p in fake.samples],[0,2,3])
        self.assertAlmostEqual(fake.samples[1][3],.06)
        self.assertAlmostEqual(fake.samples[2][3],.02)

    def test_slow_input_does_not_replay_stale_frames(self):
        fake=FakeDriver();d=FrameScheduledDriver(fake)
        d.control(0,20.,0.);d.control(1,25.,3.,dt=.12)
        self.assertEqual(len(fake.samples),2)
        self.assertEqual(fake.samples[-1][:3],(1,25.,3.))
        self.assertAlmostEqual(fake.samples[-1][3],.12)

    def test_held_reply_does_not_share_mutable_command(self):
        fake=FakeDriver();d=FrameScheduledDriver(fake)
        reply=d.control(0,20.,0.);reply[0]=30.
        self.assertEqual(d.control(1,20.,0.)[0],0.)


if __name__=='__main__':unittest.main()
