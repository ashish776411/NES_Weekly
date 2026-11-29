"""Financial/temporal correctness, analytic gradient and constrained optimum tests."""
from copy import deepcopy
import hashlib
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from planning.data import PlanningData
from planning.simulation import PlanProblem
from planning.optimizer import maximize, project_budget, linear_oracle
from planning.reporting import write_comparison
from planning.workbook import read_review_workbook
from model import load_model


class PlanningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = PlanningData()
        cls.problem = PlanProblem(cls.d)
        cls.optimized, cls.solver = maximize(cls.problem)

    def test_forward_matches_original_equation_and_saved_context(self):
        d, problem = self.d, self.problem
        sim = problem.simulate(d.x0)
        a = d.initial.copy()
        explicit = []
        for spend in sim['spend']:
            a = spend+d.rho*a
            explicit.append(a.copy())
        np.testing.assert_allclose(sim['A'], explicit, rtol=1e-14)
        expected = d.base*d.context + (d.media_context.reshape(d.T, -1)[:, :, None]*
                    d.beta.reshape(1, -1, d.V)*sim['A'].reshape(d.T, -1, d.V)/
                    (d.K.reshape(1, -1, d.V)+sim['A'].reshape(d.T, -1, d.V))).sum(-1).reshape(d.T, d.B, d.R)
        np.testing.assert_allclose(sim['total'], expected, rtol=1e-13)
        constants = pd.read_csv(d.source/'model_constants.csv')
        idx = pd.MultiIndex.from_frame(d.features[['week', 'brand', 'region']])
        constants = constants.set_index(['week', 'brand', 'region']).reindex(idx)
        np.testing.assert_allclose(d.base.reshape(-1), constants.baseline_volume_kg, rtol=1e-12)
        np.testing.assert_allclose(d.media_context.reshape(-1), constants.media_context_multiplier, atol=1e-9)

    def test_finite_difference_spend_gradient_national_regional_and_boundary_weeks(self):
        d, p = self.d, self.problem
        x = d.x0.copy()
        _, gradient = p.value_gradient(x)
        for t in [0, 28, d.Tp-1]:
            for lever in [d.levers.index('KitKat__East__amazon'), d.levers.index('KitKat__National__national_tv')]:
                plus, minus = x.copy(), x.copy()
                plus[t, lever] += 1e-4
                minus[t, lever] -= 1e-4
                numeric = (p.value_gradient(plus, False)-p.value_gradient(minus, False))/2e-4
                self.assertAlmostEqual(numeric, gradient[t, lever], delta=2e-7)

    def test_zero_new_spend_has_no_incremental_credit_but_existing_carryover(self):
        sim = self.problem.simulate(np.zeros_like(self.d.x0))
        np.testing.assert_array_equal(sim['incremental_volume'], 0)
        self.assertGreater(sim['media'].sum(), 0)
        np.testing.assert_allclose(sim['total'], sim['reference_total'])

    def test_national_cost_is_counted_once_and_tail_has_no_new_spend(self):
        d, p = self.d, self.problem
        sim = p.simulate(d.x0)
        self.assertAlmostEqual((sim['spend']-d.outside).sum()*d.unit, d.budget*d.unit, places=5)
        np.testing.assert_array_equal(sim['spend'][d.Tp:], 0)
        self.assertGreater(sim['incremental_nr'][d.Tp:].sum(), 0)
        np.testing.assert_allclose(sim['incremental_nr'], sim['incremental_volume']*p.prices)
        self.assertAlmostEqual(p.value_gradient(d.x0, False)*1e7, sim['incremental_nr'].sum(), places=4)

    def test_concavity_under_temporal_and_national_delivery(self):
        d, p = self.d, self.problem
        a = d.x0
        b = self.optimized
        f = lambda x: p.value_gradient(x, False)
        for w in [.1, .4, .8]:
            self.assertGreaterEqual(f(w*a+(1-w)*b)+1e-10, w*f(a)+(1-w)*f(b))

    def test_optimizer_global_gap_budget_bounds_and_all_locks(self):
        d, p = self.d, self.problem
        self.assertTrue(self.solver['success'])
        self.assertLessEqual(self.solver['relative_gap'], 1e-5)
        self.assertTrue(d.check(self.optimized)['feasible'])
        np.testing.assert_array_equal(self.optimized[d.locked], d.x0[d.locked])
        self.assertEqual(int(d.locked.sum()), 212)
        self.assertEqual(int((d.locked & (d.x0 == 0)).sum()), 42)
        self.assertGreater(p.value_gradient(self.optimized, False), p.value_gradient(d.x0, False))

    def test_projection_bounds_and_analytic_two_vehicle_optimum(self):
        lo, hi = np.array([1., 0., 3.]), np.array([2., 7., 3.])
        result = project_budget(np.array([-1., 15., 4.]), lo, hi, 8.)
        np.testing.assert_allclose(result, [1., 4., 3.], atol=1e-12)
        np.testing.assert_allclose(linear_oracle(np.array([5., 2., 100.]), lo, hi, 8.), [2., 3., 3.])
        class AnalyticProblem:
            def __init__(self):
                self.data = SimpleNamespace(x0=np.array([[4., 4.]]), lower=np.zeros((1, 2)), upper=np.ones((1, 2))*8, budget=8.)
                self.data.check = lambda x: {'feasible': bool((x >= 0).all() and (x <= 8).all() and abs(x.sum()-8) < 1e-8)}
            def value_gradient(self, x, gradient=True):
                weights = np.array([[4., 9.]])
                value = float(np.sum(weights*x/(1+x)))
                return (value, weights/(1+x)**2) if gradient else value
        x, report = maximize(AnalyticProblem(), relative_gap=1e-9, absolute_gap_inr=.001)
        self.assertTrue(report['success'])
        np.testing.assert_allclose(x, [[3., 5.]], atol=2e-6)

    def test_candidate_reordering_is_keyed_and_missing_duplicate_nan_rejected(self):
        d = self.d
        frame = d.plan[['week', 'lever_id', 'planned_spend_inr']].sample(frac=1, random_state=7)
        np.testing.assert_allclose(d.candidate(frame=frame), d.x0, atol=1e-12)
        for bad in [frame.iloc[:-1], pd.concat([frame, frame.iloc[:1]])]:
            with self.assertRaises(ValueError):
                d.candidate(frame=bad)
        frame.iloc[0, 2] = np.nan
        with self.assertRaises(ValueError):
            d.candidate(frame=frame)
        broken = d.x0.copy()
        broken[d.locked] += 1.
        self.assertFalse(d.check(broken)['feasible'])

    def test_edited_features_recompute_and_new_model_recomputes_bridge(self):
        original = self.d
        d = PlanningData(model_run=ROOT/'example_run')
        np.testing.assert_allclose(d.initial, original.initial, atol=1e-12)
        features = d.features.copy()
        features['price_index_comp'] += .01
        d.set_features(features)
        self.assertFalse(np.allclose(d.context, original.context))
        features = features.iloc[:-1]
        with self.assertRaises(ValueError):
            d.set_features(features)

    def test_workbook_import_matches_csv_and_rejects_editable_formulas(self):
        d = self.d
        path = d.source/'optimizer_review_2027.xlsx'
        plan, features = read_review_workbook(path, d)
        np.testing.assert_allclose(d.candidate(frame=plan), d.x0, atol=1e-12)
        pd.testing.assert_frame_equal(features.sort_index(axis=1), d.features.sort_index(axis=1), check_dtype=False, atol=1e-8)
        with tempfile.TemporaryDirectory() as tmp:
            altered = Path(tmp)/'formula.xlsx'
            with ZipFile(path) as src, ZipFile(altered, 'w') as dst:
                for info in src.infolist():
                    content = src.read(info.filename)
                    if info.filename == 'xl/worksheets/sheet2.xml':
                        root = ET.fromstring(content)
                        ns = '{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
                        target = root.find(f'.//{ns}c[@r="H6"]')
                        self.assertIsNotNone(target)
                        ET.SubElement(target, ns+'f').text = '1+1'
                        content = ET.tostring(root)
                    dst.writestr(info, content)
            with self.assertRaises(ValueError):
                read_review_workbook(altered, d)

    def test_reports_reconcile_and_leave_inputs_unchanged(self):
        d = self.d
        sources = list(d.source.rglob('*'))
        before = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources if p.is_file()}
        with tempfile.TemporaryDirectory() as tmp:
            result = write_comparison(self.problem, self.optimized, tmp, 'optimized', self.solver)
            media = pd.read_csv(Path(tmp)/'optimized/weekly_media_impacts.csv')
            nonmedia = pd.read_csv(Path(tmp)/'optimized/nonmedia_baseline_impacts.csv')
            weekly = pd.read_csv(Path(tmp)/'optimized/weekly_predictions.csv')
            idx = ['week', 'brand', 'region']
            predicted = weekly.set_index(idx).predicted_volume_kg
            assembled = weekly.set_index(idx).baseline_volume_kg + nonmedia.groupby(idx).allocated_volume_kg.sum() + media.groupby(idx).total_media_volume_kg.sum()
            np.testing.assert_allclose(assembled.reindex(predicted.index), predicted, rtol=1e-12)
            self.assertAlmostEqual(media.incremental_nr_inr.sum(), result['optimized']['predicted_incremental_nr_inr'], places=4)
        after = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources if p.is_file()}
        self.assertEqual(before, after)


if __name__ == '__main__':
    unittest.main()
