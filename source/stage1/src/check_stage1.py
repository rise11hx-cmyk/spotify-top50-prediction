"""Focused boundary checks for Stage 1. Run with python src/check_stage1.py."""
import unittest

import numpy as np
import pandas as pd

from stage1 import FEATURES, chart_calendar, cohort, compute_features, make_labels


class Stage1BoundaryChecks(unittest.TestCase):

    def test_missing_chart_and_partial_chart_are_different(self):
        frame = pd.DataFrame({'date':pd.to_datetime(['2024-01-01']*200+['2024-01-03']*199),
                              'rank':list(range(1,201))+list(range(2,201))})
        got = chart_calendar(frame)
        self.assertEqual(got.status.tolist(), ['complete','missing','partial'])
        self.assertEqual(got.missing_ranks.iloc[2], '1')

    def test_off_chart_day_keeps_rank_and_endpoint_change_unknown(self):
        week = pd.DataFrame({'date':pd.date_range('2024-10-01',periods=7),'day':range(1,8),
                             'rank':[120,100,np.nan,95,92,90,np.nan],
                             'streams':[20000,24000,np.nan,25000,26000,28000,np.nan]})
        threshold = pd.Series(50000,index=week.date)
        feat,_ = compute_features(week,threshold)
        self.assertEqual(set(feat),set(FEATURES))
        self.assertEqual(feat['day7_offchart'],1)
        self.assertTrue(np.isnan(feat['day7_rank']) and np.isnan(feat['rank_gain']))
        self.assertEqual((feat['onchart_days'],feat['longest_streak'],feat['exit_count']),(5,3,2))
        self.assertEqual(feat['comparable_pairs'],3)

    def test_label_includes_d8_and_d28_and_does_not_bridge_off_chart(self):
        days = list(range(8,29))
        state = [3 if day in {8,9,11,28} else 0 for day in days]
        panel = pd.DataFrame({'track_id':['song']*21,'day':days,'state':state})
        row = make_labels(panel,['song']).iloc[0]
        self.assertEqual((row.y,row.y3,row.first_top50_day,row.top50_days_future,row.longest_top50_streak),
                         (1,0,8,4,2))
        panel['state'] = [3 if day==28 else 0 for day in days]
        self.assertEqual(make_labels(panel,['song']).first_top50_day.iloc[0],28)

    def test_incomplete_calendar_excludes_whole_window(self):
        dates = pd.date_range('2024-01-01','2024-06-01')
        calendar = pd.DataFrame({'date':dates,'status':['partial' if d.day==17 and d.month==4 else 'complete' for d in dates]})
        daily = pd.DataFrame({'track_id':['partial','eligible','preexisting','cutoff'],
                              'date':pd.to_datetime(['2024-04-09','2024-04-20','2024-01-05','2024-05-24']),
                              'rank':[72,51,61,84]})
        sample, audited = cohort(daily,calendar)
        self.assertEqual(sample.track_id.tolist(),['eligible'])
        self.assertEqual(audited.set_index('track_id').exclusion_reason.to_dict(),
                         {'partial':'incomplete_chart','eligible':'eligible','preexisting':'washout',
                          'cutoff':'incomplete_followup'})

if __name__ == '__main__':
    unittest.main()

