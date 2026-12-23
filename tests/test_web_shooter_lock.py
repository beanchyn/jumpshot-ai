"""Unit tests of the association logic; synthetic landmarks, no model download."""
import unittest
from types import SimpleNamespace
import numpy as np
from shooter_lock import ShooterLock


def pose(x, y, size=.20):
    points = [SimpleNamespace(x=x, y=y, visibility=0.) for _ in range(33)]
    for idx, px, py in (
        (0, x, y-.6*size),
        (11, x-.4*size, y), (12, x+.4*size, y),
        (23, x-.3*size, y+size), (24, x+.3*size, y+size),
    ):
        points[idx] = SimpleNamespace(x=px, y=py, visibility=.99)
    return points


def scene(*actors):
    frame = np.zeros((400, 400, 3), dtype=np.uint8)
    for points, bgr in actors:
        x = int(400 * (points[11].x + points[12].x)/2)
        y = int(400 * (points[11].y + .23 * (points[23].y-points[11].y)))
        frame[max(0,y-23):y+24, max(0,x-23):x+24] = bgr
    return frame


BLUE = (220, 50, 20)
WHITE = (220, 220, 220)


class ShooterLockTests(unittest.TestCase):
    def test_order_changes_do_not_change_subject(self):
        p, other = pose(.30, .40), pose(.72, .36)
        lock = ShooterLock((.30, .45))
        self.assertIs(lock.select([other,p], scene((p,BLUE),(other,WHITE)), 0.), p)
        for idx in range(1,12):
            p = pose(.30+idx*.006,.40)
            people = [p,other] if idx%2 else [other,p]
            self.assertIs(lock.select(people, scene((p,BLUE),(other,WHITE)), idx/30), p)

    def test_occlusion_does_not_use_background(self):
        p, other = pose(.30,.40), pose(.36,.40)
        lock = ShooterLock((.30,.45))
        self.assertIs(lock.select([p],scene((p,BLUE)),0.),p)
        self.assertIsNone(lock.select([other],scene((other,WHITE)),.1))
        self.assertIs(lock.select([p],scene((p,BLUE)),.2),p)
        self.assertIsNone(lock.select([],scene(),1.2))
        self.assertTrue(lock.expired)
        self.assertIsNone(lock.select([p],scene((p,BLUE)),1.3))

    def test_ambiguous_initial_seed_skips(self):
        p, other = pose(.45,.40),pose(.55,.40)
        lock = ShooterLock((.50,.45))
        self.assertIsNone(lock.select([p,other],scene((p,BLUE),(other,WHITE)),0.))
        self.assertIsNone(lock.last)

    def test_distant_candidate_not_accepted(self):
        p = pose(.80,.40)
        lock = ShooterLock((.20,.45))
        self.assertIsNone(lock.select([p],scene((p,BLUE)),0.))
        self.assertIsNone(lock.select([p],scene((p,BLUE)),1.1))
        self.assertTrue(lock.expired)

    def test_missing_shoulders_rejected(self):
        p = pose(.30,.40)
        p[11].visibility = .1
        lock = ShooterLock((.30,.45))
        self.assertIsNone(lock.select([p],scene((p,BLUE)),0.))

    def test_returns_original_landmarks_unchanged(self):
        p = pose(.30,.40)
        lock = ShooterLock((.30,.45))
        before = [(i.x,i.y,i.visibility) for i in p]
        self.assertIs(lock.select([p],scene((p,BLUE)),0.),p)
        self.assertEqual(before, [(i.x,i.y,i.visibility) for i in p])

if __name__ == "__main__":
    unittest.main()
