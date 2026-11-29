"""Strict keyed loading; all public spend/volume/price fields keep INR/kg units."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit

from model import parameter_layout

DEFAULT_INPUTS = Path(__file__).resolve().parents[1] / 'planning_inputs' / '2027'


def aligned(frame, keys, index, label):
    """Reject duplicates, omitted zeros and unexpected keys, then order explicitly."""
    if frame.duplicated(keys).any():
        raise ValueError(f'{label}: duplicate keys {keys}')
    result = frame.set_index(keys)
    if len(result) != len(index) or not result.index.isin(index).all():
        raise ValueError(f'{label}: keys must exactly cover the expected grid; zeros must be explicit')
    return result.reindex(index)


def numbers(frame, columns, label, nonnegative=False):
    values = frame[columns].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (nonnegative and (values < 0).any()):
        raise ValueError(f'{label}: requires finite ' + ('nonnegative ' if nonnegative else '') + 'numbers')
    return values


def booleans(series, label):
    mapped = series.astype(str).str.lower().map({'true': True, 'false': False, '1': True, '0': False})
    if mapped.isna().any():
        raise ValueError(f'{label}: use explicit True/False flags')
    return mapped.to_numpy(dtype=bool)


class PlanningData:
    def __init__(self, source=DEFAULT_INPUTS, model_run=None, future_features=None):
        self.source = Path(source).resolve()
        self.rules = json.loads((self.source / 'constraints.json').read_text())
        r = self.rules
        if (r['objective'] != 'maximize_incremental_net_revenue_at_fixed_annual_spend'
                or not all(r['allow_reallocation'].values())
                or r.get('other_minimum_allocations') is not None
                or r.get('other_maximum_allocations') is not None
                or r.get('weekly_total_budgets_locked')
                or r['tail_new_spend_inr'] != 0
                or not r['prices_and_nonmedia_held_fixed_during_optimization']):
            raise ValueError('Unsupported aggregate rules. This solver supports annual budget, row bounds, row locks and the buying map. Do not silently add other rules.')
        if r['lock']['brand'] != 'KitKat' or r['lock']['vehicle_id'] != 'billboards':
            raise ValueError('This release requires the agreed KitKat Billboards lock')
        self.model_path = Path(model_run).resolve() if model_run else self.source / 'model_bundle'
        self.meta = json.loads((self.model_path / 'metadata.json').read_text())
        fit = json.loads((self.model_path / 'fit.json').read_text())
        if not fit['success'] or fit.get('posterior_sampled', False):
            raise ValueError('Planning requires a converged MAP fit; posterior planning is not implemented')
        m = self.meta
        self.brands, self.regions, self.vehicles = m['brands'], m['regions'], m['vehicles']
        B, R, V, F, C = map(len, [self.brands, self.regions, self.vehicles, m['features'], m['channels']])
        self.B, self.R, self.V = B, R, V
        self.E = B * R * V
        self.entities = pd.MultiIndex.from_product([self.brands, self.regions, self.vehicles], names=['brand', 'region', 'vehicle_id'])
        cfg = m['config']
        self.unit = float(cfg['spend_unit_inr'])
        volume_unit = float(cfg['volume_unit_kg'])
        layout = parameter_layout(B, R, V, F, C, 2 * int(cfg['fourier_order']))
        with np.load(self.model_path / 'fitted_parameters.npz', allow_pickle=False) as archive:
            theta = archive['theta']
        if theta.shape != (layout.size,) or not np.isfinite(theta).all():
            raise ValueError('Fitted parameter vector does not match the model metadata')
        p = layout.unpack(theta)
        self.parameters = p
        self.beta = (np.exp(p['log_beta_group'][:, None, :] + cfg['regional_pooling_sd'] * p['beta_offset']) * volume_unit).reshape(-1)
        self.K = np.broadcast_to(np.exp(p['log_K'])[:, None, :], (B, R, V)).reshape(-1)
        self.rho = np.broadcast_to(expit(p['rho_logit'])[m['channel_index']][None, None, :], (B, R, V)).reshape(-1)
        self.alpha = float(expit(p['alpha_logit'])[0])

        calendar = pd.read_csv(self.source / 'calendar.csv').sort_values('plan_bucket')
        self.weeks = calendar.week.astype(str).tolist()
        self.Tp = len(calendar)
        if self.Tp != r['planning_buckets'] or calendar.week.duplicated().any():
            raise ValueError('Calendar bucket count/uniqueness mismatch')
        starts = pd.to_datetime(calendar.plan_start_in_week)
        ends = pd.to_datetime(calendar.plan_end_in_week)
        if (str(starts.iloc[0].date()) != r['plan_start'] or str(ends.iloc[-1].date()) != r['plan_end']
                or not ((ends-starts).dt.days.to_numpy()+1 == calendar.days_in_plan.to_numpy()).all()
                or not (starts.iloc[1:].to_numpy() == (ends.iloc[:-1]+pd.Timedelta(days=1)).to_numpy()).all()):
            raise ValueError('Calendar must cover every planning day exactly once')
        self.all_weeks = pd.date_range(self.weeks[0], periods=self.Tp + r['carryover_tail_weeks'], freq='7D').strftime('%Y-%m-%d').tolist()
        if self.all_weeks[:self.Tp] != self.weeks:
            raise ValueError('Model weeks must be consecutive seven-day buckets')
        self.T = len(self.all_weeks)
        self.calendar = calendar

        plan = pd.read_csv(self.source / 'business_plan_weekly.csv')
        self.levers = sorted(plan.lever_id.unique())
        self.L = len(self.levers)
        self.plan_index = pd.MultiIndex.from_product([self.weeks, self.levers], names=['week', 'lever_id'])
        self.plan = aligned(plan, ['week', 'lever_id'], self.plan_index, 'business plan').reset_index()
        self.x0 = numbers(self.plan, ['planned_spend_inr'], 'business plan', True).reshape(self.Tp, self.L) / self.unit
        self.lower = numbers(self.plan, ['lower_bound_inr'], 'lower bounds', True).reshape(self.Tp, self.L) / self.unit
        self.upper = numbers(self.plan, ['upper_bound_inr'], 'upper bounds', True).reshape(self.Tp, self.L) / self.unit
        self.locked = booleans(self.plan.is_locked, 'is_locked').reshape(self.Tp, self.L)
        mandatory = ((self.plan.brand == 'KitKat') & (self.plan.vehicle_id == 'billboards')).to_numpy().reshape(self.Tp, self.L)
        if not self.locked[mandatory].all():
            raise ValueError('All KitKat Billboards rows, including zero-spend weeks, must be locked')
        stated_locks = numbers(self.plan, ['locked_spend_inr'], 'locked spend', True).reshape(self.Tp, self.L) / self.unit
        if not np.allclose(stated_locks[self.locked], self.x0[self.locked], rtol=0, atol=1e-8/self.unit):
            raise ValueError('Locked spend must equal the business plan')
        self.lower[self.locked] = self.x0[self.locked]
        self.upper[self.locked] = self.x0[self.locked]
        self.budget = float(r['annual_budget_inr']) / self.unit
        if not np.isfinite(self.budget) or self.budget <= 0 or np.any(self.upper < self.lower):
            raise ValueError('Invalid budget or row bounds')
        if self.lower.sum() > self.budget + 1e-8 or self.upper.sum() < self.budget - 1e-8:
            raise ValueError('Budget is infeasible with these bounds')

        buying = pd.read_csv(self.source / 'buying_map.csv')
        buying = aligned(buying, ['brand', 'region', 'vehicle_id'], self.entities, 'buying map').reset_index()
        self.entity_lever = pd.Index(self.levers).get_indexer(buying.lever_id)
        self.shares = numbers(buying, ['delivery_fraction'], 'buying shares', True).reshape(-1)
        if (self.entity_lever < 0).any() or (self.shares <= 0).any():
            raise ValueError('Invalid lever or nonpositive delivery fraction in buying map')
        if not np.allclose(np.bincount(self.entity_lever, weights=self.shares, minlength=self.L), 1, atol=1e-8, rtol=0):
            raise ValueError('Each purchase lever must distribute exactly 100% of its spend')
        self.buying = buying
        for field in ['brand', 'buying_scope', 'buying_region', 'media_channel', 'vehicle_id']:
            if self.plan.groupby('lever_id')[field].nunique().max() != 1:
                raise ValueError(f'Inconsistent {field} for a buying lever')
            lookup = self.plan.drop_duplicates('lever_id').set_index('lever_id')[field]
            if not (buying[field].to_numpy() == buying.lever_id.map(lookup).to_numpy()).all():
                raise ValueError(f'Buying map and business plan disagree on {field}')
        expected_channels = np.tile(np.array(m['channels'])[m['channel_index']], B*R)
        if not (buying.media_channel.to_numpy() == expected_channels).all():
            raise ValueError('Buying-map channel must match the fitted vehicle channel')

        state_week = str((pd.Timestamp(self.weeks[0]) - pd.Timedelta(days=7)).date())
        states = pd.read_csv(self.source / 'adstock_states.csv')
        states = aligned(states[states.state_week_ending == state_week], ['brand', 'region', 'vehicle_id'], self.entities, 'initial adstock')
        self.initial = numbers(states, ['accumulated_input_inr'], 'initial adstock', True).reshape(-1) / self.unit
        if model_run:
            # Closing state depends on rho: reconstruct it for a newly fitted model.
            from model import load_model
            fitted_model, fitted_theta = load_model(self.model_path)
            self.initial = fitted_model.forward(fitted_theta)['all_A'][-1].reshape(-1)
            last = pd.Timestamp(m['weeks'][-1])
            bridge = pd.read_csv(self.source / 'bridge_spend_weekly.csv')
            bridge_weeks = pd.date_range(last + pd.Timedelta(days=7), pd.Timestamp(state_week), freq='7D').strftime('%Y-%m-%d').tolist()
            if pd.Timestamp(state_week) < last:
                raise ValueError('New model history ends after the required initial state')
            bridge = bridge[bridge.week.isin(bridge_weeks)]
            bridge_idx = pd.MultiIndex.from_product([bridge_weeks, self.brands, self.regions, self.vehicles], names=['week', 'brand', 'region', 'vehicle_id'])
            bridge = aligned(bridge, list(bridge_idx.names), bridge_idx, 'bridge spend')
            for spend in numbers(bridge, ['spend_inr'], 'bridge spend', True).reshape(len(bridge_weeks), self.E) / self.unit:
                self.initial = spend + self.rho * self.initial

        model_idx = pd.MultiIndex.from_product([self.all_weeks, self.brands, self.regions, self.vehicles], names=['week', 'brand', 'region', 'vehicle_id'])
        outside = aligned(pd.read_csv(self.source / 'model_week_spend.csv'), list(model_idx.names), model_idx, 'model week spend')
        self.outside = numbers(outside, ['outside_plan_fixed_spend_inr'], 'outside-plan spend', True).reshape(self.T, self.E) / self.unit
        features = pd.read_csv(future_features or self.source / 'future_features.csv')
        self.set_features(features)
        if not self.check(self.x0)['feasible']:
            raise ValueError('Business plan does not satisfy budget/bounds/locks')

    def set_features(self, frame):
        idx = pd.MultiIndex.from_product([self.all_weeks, self.brands, self.regions], names=['week', 'brand', 'region'])
        features = aligned(frame, list(idx.names), idx, 'future features')
        expected_role = np.repeat(['planning'] * self.Tp + ['carryover_tail'] * (self.T-self.Tp), self.B*self.R)
        if not (features.role.to_numpy() == expected_role).all():
            raise ValueError('Feature roles must match planning and tail calendar')
        m, p = self.meta, self.parameters
        raw = numbers(features, m['features'], 'nonmedia features').reshape(self.T, self.B, self.R, -1)
        pre = pd.read_csv(self.model_path / 'preprocessing.csv')
        pre_idx = pd.MultiIndex.from_product([self.brands, m['features']], names=['brand', 'feature'])
        pre = aligned(pre, ['brand', 'feature'], pre_idx, 'preprocessing')
        center = numbers(pre, ['reference'], 'preprocessing').reshape(self.B, -1)
        scale = numbers(pre, ['scale'], 'preprocessing', True).reshape(self.B, -1)
        if (scale <= 0).any():
            raise ValueError('Preprocessing scales must be positive')
        z = (raw-center[None, :, None, :]) / scale[None, :, None, :]
        self.log_multipliers = z * p['gamma'][None, :, None, :]
        self.log_context = self.log_multipliers.sum(axis=-1)
        self.context = np.exp(self.log_context)
        self.media_context = np.exp(self.alpha * self.log_context)
        time = (pd.to_datetime(self.all_weeks)-pd.Timestamp(m['weeks'][0])).days.to_numpy()/365.25
        fourier = np.column_stack([fn(k*2*np.pi*time) for k in range(1, m['config']['fourier_order']+1) for fn in [np.sin, np.cos]])
        log_base = p['eta'][None] + time[:, None, None]*p['trend'][None, :, None] + np.einsum('tl,bl->tb', fourier, p['season'])[:, :, None]
        self.base = np.exp(log_base)*m['config']['volume_unit_kg']
        self.nrkg = numbers(features, ['net_realization_inr_per_kg'], 'NR/kg', True).reshape(self.T, self.B, self.R)
        if not all(np.isfinite(a).all() for a in [self.context, self.media_context, self.base]):
            raise ValueError('Nonmedia features cause numerical overflow')
        self.features = features.reset_index()

    def check(self, x):
        x = np.asarray(x)
        if x.shape != self.x0.shape or not np.isfinite(x).all():
            return {'feasible': False, 'reason': 'Incorrect plan shape or nonfinite spend'}
        tol = .01  # one paisa in public INR units
        error = abs(x.sum()-self.budget)*self.unit
        locks = float(np.max(np.abs(x[self.locked]-self.x0[self.locked]), initial=0)*self.unit)
        lower = float(np.max(self.lower-x, initial=0)*self.unit)
        upper = float(np.max(x-self.upper, initial=0)*self.unit)
        return {'feasible': bool(max(error, locks, lower, upper) <= tol),
                'annual_budget_error_inr': float(error), 'maximum_lock_error_inr': locks,
                'maximum_lower_bound_violation_inr': lower, 'maximum_upper_bound_violation_inr': upper,
                'locked_rows': int(self.locked.sum()), 'locked_zero_rows': int((self.locked & (self.x0 == 0)).sum())}

    def candidate(self, path=None, frame=None):
        if frame is None:
            if path is None:
                return self.x0.copy()
            frame = pd.read_csv(path)
        frame = aligned(frame, ['week', 'lever_id'], self.plan_index, 'candidate plan')
        column = 'spend_inr' if 'spend_inr' in frame else 'planned_spend_inr'
        return numbers(frame, [column], 'candidate spend', True).reshape(self.Tp, self.L)/self.unit
