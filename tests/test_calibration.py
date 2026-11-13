import unittest
from nba_calibration import fit_platt, calibrate, reliability, paired_day_bootstrap, assess


class CalibrationTests(unittest.TestCase):
    def test_overconfidence_is_softened(self):
        pairs=[(.9,1)]*75+[(.9,0)]*25+[(.1,0)]*75+[(.1,1)]*25
        p=fit_platt(pairs)
        self.assertTrue(p['converged'])
        self.assertTrue(.70 < calibrate(.9,p) < .80)
        self.assertAlmostEqual(calibrate(.1,p),1-calibrate(.9,p))

    def test_small_and_constant_samples_rejected(self):
        for pairs in ([ (.5,1) ],[(.5,0),(.5,1)]*100):
            with self.assertRaises(ValueError): fit_platt(pairs)

    def test_invalid_probability_rejected(self):
        for p in (-1,float('nan'),True):
            with self.assertRaises(ValueError): reliability([(p,1)])

    def test_perfect_reliability_bins(self):
        r=reliability([(0.,0),(1.,1)])
        self.assertEqual(r['ece'],0)
        self.assertEqual(r['bins'][0]['games'],1)
        self.assertEqual(r['bins'][-1]['games'],1)

    def test_test_labels_cannot_change_calibration_fit(self):
        rows=[]
        for i in range(200):
            rows.append(dict(season=2025,date=f'2025-05-{i%25+1:02d}',probability=.7 if i%2 else .3,result=(i//2)%2))
        for i in range(25):
            rows.append(dict(season=2026,date=f'2026-01-{i+1:02d}',probability=.6,result=i%2))
        before=assess(rows)['parameters']
        for r in rows:
            if r['season']==2026: r['result']=1-r['result']
        self.assertEqual(before,assess(rows)['parameters'])

    def test_bootstrap_is_paired_deterministic(self):
        rows=[dict(date=f'2026-01-{i+1:02d}',probability=.6,result=i%2) for i in range(25)]
        p=dict(intercept=0,slope=1)
        r=paired_day_bootstrap(rows,p,100)
        self.assertEqual(r,paired_day_bootstrap(rows,p,100))
        for m in r['metrics'].values(): self.assertAlmostEqual(m['delta_calibrated_minus_raw'],0)


if __name__=='__main__': unittest.main()
