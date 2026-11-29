"""Synthetic weekly confectionery data. No halo/cannibalization is generated.

Run python generate_weekly.py. Dependencies: numpy, pandas.
Seed inputs are included, so the delivered archive is self-contained.
"""
from pathlib import Path
import hashlib
import json
import shutil
import zipfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
SEED = 20261128
FIRST = pd.Timestamp('2022-01-01')
LAST = pd.Timestamp('2026-10-31')
WEEKS = pd.date_range(FIRST, LAST, freq='W-SAT')
ALL_WEEKS = pd.date_range(FIRST-pd.Timedelta(weeks=26), LAST, freq='W-SAT')
REGIONS = ['North', 'South', 'East', 'West']
BRANDS = ['KitKat', 'Munch', 'Milkybar']
ALPHA = {'Television':1.15,'Digital video':1.35,'Paid social':1.60,'Retail media':1.25,'Outdoor':1.10}
DECAY = {'national_tv':.75,'regional_tv':.68,'youtube':.55,'hotstar_lineage':.60,'meta':.40,
         'amazon':.20,'flipkart':.20,'blinkit':.20,'zepto':.20,'instamart':.20,'billboards':.62,'transit':.58}
AUDIENCE = {'North':252_000_000,'South':225_000_000,'East':162_000_000,'West':261_000_000}
MOVABLE = {
    'holi':{2021:'03-29',2022:'03-18',2023:'03-08',2024:'03-25',2025:'03-14',2026:'03-04'},
    'dussehra':{2021:'10-15',2022:'10-05',2023:'10-24',2024:'10-12',2025:'10-02',2026:'10-20'},
    'diwali':{2021:'11-04',2022:'10-24',2023:'11-12',2024:'10-31',2025:'10-20',2026:'11-08'},
}
FIXED = {'new_year':'01-01','republic_day':'01-26','valentines_day':'02-14',
         'womens_day':'03-08','independence_day':'08-15','gandhi_jayanti':'10-02','christmas':'12-25'}


def write(df, path):
    dest=ROOT/path; dest.parent.mkdir(parents=True,exist_ok=True)
    df.to_csv(dest,index=False,float_format='%.10f')


def sat(d):
    d=pd.Timestamp(d)
    return d+pd.Timedelta(days=(5-d.dayofweek)%7)


def iso(d):
    return pd.Timestamp(d).strftime('%Y-%m-%d')


def stage_seed_inputs():
    p=ROOT/'generator_inputs'; p.mkdir(parents=True,exist_ok=True)
    required=['monthly_media_seed.csv','monthly_features_seed.csv','response_scale_seed.csv',
              'contracts_seed.csv','monthly_contract_delivery_seed.csv','contract_payments_seed.csv',
              'region_lookup.csv','vehicle_lookup.csv']
    if all((p/name).exists() for name in required):
        return
    old=ROOT.parent/'nestle_confectionery_synthetic_v1'
    if not old.exists():
        raise FileNotFoundError('Use the delivered archive, which includes generator_inputs.')
    monthly=pd.concat([pd.read_csv(old/'data/media_warmup_before_history.csv'),
                       pd.read_csv(old/'data/media_monthly.csv')],ignore_index=True)
    write(monthly,'generator_inputs/monthly_media_seed.csv')
    shutil.copy2(old/'data/features_monthly.csv',p/'monthly_features_seed.csv')
    selected=pd.read_csv(old/'ground_truth/media_parameters.csv')[[
        'region','brand','vehicle_id','hill_slope','reference_neutral_baseline_kg',
        'amplitude_fraction_of_reference_baseline']]
    write(selected,'generator_inputs/response_scale_seed.csv')
    for src,dst in [('data/media_contracts.csv','contracts_seed.csv'),
                    ('data/contract_delivery_schedule.csv','monthly_contract_delivery_seed.csv'),
                    ('data/contract_payment_schedule.csv','contract_payments_seed.csv'),
                    ('metadata/region_lookup.csv','region_lookup.csv'),
                    ('metadata/vehicle_lookup.csv','vehicle_lookup.csv')]:
        shutil.copy2(old/src,p/dst)


def main():
    stage_seed_inputs()
    rng=np.random.default_rng(SEED)
    inputs=ROOT/'generator_inputs'
    monthly_media=pd.read_csv(inputs/'monthly_media_seed.csv').fillna({'contract_ids':''})
    monthly_features=pd.read_csv(inputs/'monthly_features_seed.csv')
    scale=pd.read_csv(inputs/'response_scale_seed.csv')
    vehicles=pd.read_csv(inputs/'vehicle_lookup.csv')
    write(vehicles,'metadata/vehicle_lookup.csv')
    shutil.copy2(inputs/'region_lookup.csv',ROOT/'metadata/region_lookup.csv')
    vids=vehicles.vehicle_id.tolist()
    keys=['week','region','brand']

    # An event's flag belongs to the Sunday-Saturday week containing its date.
    event_rows=[]
    for year in range(2021,2027):
        for name,md in FIXED.items():
            event_rows.append({'event':name,'date':f'{year}-{md}','week':iso(sat(f'{year}-{md}')),
                               'calendar_type':'commercial_observance' if name in ['valentines_day','womens_day'] else 'calendar_event'})
        for name,dates in MOVABLE.items():
            event_rows.append({'event':name,'date':f'{year}-{dates[year]}',
                               'week':iso(sat(f'{year}-{dates[year]}')),'calendar_type':'chosen_common_holiday_anchor'})
    events=pd.DataFrame(event_rows)
    flag_names=list(FIXED)+list(MOVABLE)
    hol=pd.DataFrame({'week':[iso(w) for w in ALL_WEEKS]})
    for flag in flag_names:
        hol[flag]=hol.week.isin(events.loc[events.event==flag,'week']).astype(int)
    for n in [1,2]:
        dates=pd.to_datetime(events.loc[events.event=='diwali','week'])-pd.Timedelta(weeks=n)
        hol[f'diwali_pre_{n}wk']=hol.week.isin(dates.dt.strftime('%Y-%m-%d')).astype(int)
    hol['diwali_post_1wk']=hol.week.isin((pd.to_datetime(events.loc[events.event=='diwali','week'])+
                                       pd.Timedelta(weeks=1)).dt.strftime('%Y-%m-%d')).astype(int)
    hlookup=hol.set_index('week').to_dict('index')
    holiday_features=[c for c in hol if c!='week']
    holiday_source=hol[hol.week>=iso(FIRST)].copy()
    write(holiday_source,'data/holidays.csv')
    write(events,'metadata/holiday_dates.csv')
    week_calendar=pd.DataFrame({'week':[iso(w) for w in ALL_WEEKS],
                               'week_start':[iso(w-pd.Timedelta(days=6)) for w in ALL_WEEKS],
                               'days_in_week':7,'role':['media_warmup' if w<FIRST else 'modelling' for w in ALL_WEEKS]})
    write(week_calendar,'metadata/week_calendar.csv')

    # Monthly driver seeds are disaggregated using a declared mapping. Sales are
    # regenerated below with weekly carryover, rather than interpolating outcomes.
    cache={}
    for month in monthly_media.month.unique():
        first=pd.Timestamp(month)
        days=pd.date_range(first,first+pd.offsets.MonthEnd(0),freq='D')
        labels=np.array([iso(sat(d)) for d in days])
        cache[month]=(days,labels)
    media_parts=[]
    seed_media=monthly_media[(monthly_media.month>='2021-06-01')&(monthly_media.month<='2026-10-01')]
    monthly_checks=[]; monthly_audit=[]
    for row in seed_media.itertuples(index=False):
        days,labels=cache[row.month]
        unique=np.unique(labels)
        # Constant daily rates preserve each synthetic monthly envelope. There
        # are no campaign weights or weighted investment measures.
        flex=np.full(len(days),row.discretionary_spend_inr/len(days))
        contract=np.full(len(days),row.committed_spend_inr/len(days))
        national=np.full(len(days),row.national_allocated_committed_spend_inr/len(days))
        cost=flex+contract
        exposure=np.full(len(days),row.media_exposure/len(days))
        monthly_checks.append(np.isclose(cost.sum(),row.spend_inr) and np.isclose(exposure.sum(),row.media_exposure))
        included=(labels>=iso(ALL_WEEKS[0]))&(labels<=iso(LAST))
        monthly_audit.append({'month':row.month,'region':row.region,'brand':row.brand,'vehicle_id':row.vehicle_id,
                              'source_spend_inr':row.spend_inr,'allocated_spend_inr':float(cost.sum()),
                              'retained_history_and_warmup_spend_inr':float(cost[included].sum()),
                              'outside_requested_window_spend_inr':float(cost[~included].sum()),
                              'source_exposure':row.media_exposure,'allocated_exposure':float(exposure.sum())})
        for w in unique:
            mask=labels==w
            media_parts.append({'week':w,'region':row.region,'brand':row.brand,'media_channel':row.media_channel,
                                'vehicle_id':row.vehicle_id,'vehicle':row.vehicle,'buying_scope':row.buying_scope,
                                'inr_spend':float(cost[mask].sum()),'committed_spend_inr':float(contract[mask].sum()),
                                'national_allocated_committed_spend_inr':float(national[mask].sum()),
                                'discretionary_spend_inr':float(flex[mask].sum()),
                                'model_exposure':float(exposure[mask].sum()),'exposure_unit':row.exposure_unit,
                                'contract_ids':str(row.contract_ids)})
    parts=pd.DataFrame(media_parts)
    group=keys+['media_channel','vehicle_id','vehicle','buying_scope','exposure_unit']
    sums=['inr_spend','committed_spend_inr','national_allocated_committed_spend_inr','discretionary_spend_inr','model_exposure']
    def union_ids(x):
        return '|'.join(sorted({z for s in x for z in str(s).split('|') if z and z!='nan'}))
    med=parts.groupby(group,as_index=False,sort=True).agg({**{c:'sum' for c in sums},'contract_ids':union_ids})
    med=med[(med.week>=iso(ALL_WEEKS[0]))&(med.week<=iso(LAST))].reset_index(drop=True)
    is_tv=med.exposure_unit.eq('GRP')
    med['grps']=np.where(is_tv,med.model_exposure,0.)
    med['impressions']=np.where(is_tv,med.model_exposure*med.region.map(AUDIENCE)/100.,med.model_exposure)
    med['impressions_estimated']=is_tv|med.exposure_unit.eq('estimated_impressions')
    med['impressions_method']=np.where(is_tv,'synthetic_grp_x_audience_universe',
                                     np.where(med.exposure_unit.eq('estimated_impressions'),'synthetic_outdoor_estimate','synthetic_platform_impressions'))
    med['is_synthetic']=True
    history_media=med[med.week>=iso(FIRST)].reset_index(drop=True)
    investment_cols=keys+['media_channel','vehicle_id','vehicle','inr_spend','is_synthetic']
    exposure_cols=keys+['vehicle_id','model_exposure','exposure_unit','grps','impressions',
                       'impressions_estimated','impressions_method','is_synthetic']
    delivery_cols=keys+['vehicle_id','buying_scope','committed_spend_inr',
                       'national_allocated_committed_spend_inr','discretionary_spend_inr','contract_ids','is_synthetic']
    history_investment=history_media[investment_cols].copy()
    history_exposure=history_media[exposure_cols].copy()
    history_delivery=history_media[delivery_cols].copy()
    warmup=med[med.week<iso(FIRST)].copy()
    write(history_investment,'data/media_investment.csv')
    write(history_exposure,'data/media_exposure.csv')
    write(history_delivery,'data/media_delivery_details.csv')
    write(warmup[investment_cols],'data/media_warmup.csv')
    write(warmup[exposure_cols],'data/media_exposure_warmup.csv')
    write(pd.DataFrame(monthly_audit),'summaries/monthly_to_weekly_reconciliation.csv')
    write(pd.DataFrame([{'region':r,'synthetic_tv_audience_universe':n} for r,n in AUDIENCE.items()]),
          'metadata/tv_audience_assumptions.csv')

    # Raw monthly macro is stored once per month/country. The weekly derivative is
    # a calendar-day weighted level, not an invented sequence of weekly releases.
    macro_cols=['consumer_income_index','cpi_index','inflation_yoy_pct','unemployment_pct']
    macro_raw=monthly_features.groupby('month',as_index=False)[macro_cols].first()
    macro_raw['country']='India'; macro_raw['source_frequency']='monthly'; macro_raw['is_synthetic']=True
    macro_raw=macro_raw.rename(columns={'unemployment_pct':'unemployment_rate','inflation_yoy_pct':'inflation'})
    write(macro_raw,'data/macro_monthly_source.csv')
    macro_lu=macro_raw.set_index('month').to_dict('index')
    feature_lu=monthly_features.set_index(['month','region','brand']).to_dict('index')
    week_days={iso(w):pd.date_range(w-pd.Timedelta(days=6),w,freq='D') for w in WEEKS}
    macro=[]
    for w,days in week_days.items():
        months=[d.strftime('%Y-%m-01') for d in days]
        macro.append({'week':w,'country':'India',**{c:float(np.mean([macro_lu[m][c] for m in months]))
                     for c in ['consumer_income_index','cpi_index','inflation','unemployment_rate']},
                      'source_months':'|'.join(sorted(set(months))),
                      'mapping_method':'calendar_day_weighted_monthly_level','is_synthetic':True})
    macro=pd.DataFrame(macro); write(macro,'data/macro.csv')

    # Generate daily within-month weather allocations so rain sums, while
    # temperatures are averages. No raw weather values depend on a brand/channel.
    weather_monthly=monthly_features.groupby(['month','region'],as_index=False)[['temperature_c','rainfall_mm']].first()
    daily_weather={}
    for row in weather_monthly.itertuples(index=False):
        days,_=cache[row.month]
        anomalies=rng.normal(0,1.25,len(days)); anomalies-=anomalies.mean()
        rain_weights=rng.gamma(.9,1.,len(days))*(rng.random(len(days))<.65)
        if rain_weights.sum()==0: rain_weights[0]=1.
        for d,temp,rain in zip(days,row.temperature_c+anomalies,row.rainfall_mm*rain_weights/rain_weights.sum()):
            daily_weather[(iso(d),row.region)]=(float(temp),float(rain))
    weather=[]
    for w,days in week_days.items():
        for r in REGIONS:
            values=[daily_weather[(iso(d),r)] for d in days]
            weather.append({'week':w,'region':r,'temperature_c':float(np.mean([x[0] for x in values])),
                            'rainfall_mm':float(sum(x[1] for x in values)),'is_synthetic':True})
    weather=pd.DataFrame(weather); write(weather,'data/weather.csv')

    # Outcomes have one row per week-region-brand, with no media-channel copies.
    macro_lu_week=macro.set_index('week').to_dict('index')
    weather_lu=weather.set_index(['week','region']).to_dict('index')
    scale_lu=scale.set_index(['region','brand','vehicle_id']).to_dict('index')
    observed=[]; neutral={}; props={}; context={}; price_lu={}
    for w,days in week_days.items():
        for r in REGIONS:
            for b in BRANDS:
                month_features=[feature_lu[(d.strftime('%Y-%m-01'),r,b)] for d in days]
                means={c:float(np.mean([f[c] for f in month_features])) for c in
                       ['net_realization_inr_per_kg','competitor_reference_price_inr_per_kg','numeric_distribution','weighted_distribution']}
                flags=hlookup[w]
                promo=(.025 if flags['diwali'] else 0.)+(.015 if flags['valentines_day'] else 0.)
                net_price=means['net_realization_inr_per_kg']*np.exp(rng.normal(-promo,.010))
                comp=means['competitor_reference_price_inr_per_kg']*np.exp(rng.normal(0,.012))
                nd=float(np.clip(means['numeric_distribution']+rng.normal(0,.004),.1,.90))
                wd=float(np.clip(means['weighted_distribution']+rng.normal(0,.006),nd,.98))
                ratio=net_price/comp
                observed.append({'week':w,'region':r,'brand':b,'numeric_distribution':nd,'weighted_distribution':wd,
                                 'price_index_comp':ratio,'net_realization_inr_per_kg':net_price})
                ref=scale_lu[(r,b,vids[0])]['reference_neutral_baseline_kg']*7/30.4375
                elapsed=(pd.Timestamp(w)-pd.Timestamp('2021-01-01')).days/365.25
                neutral[(w,r,b)]=ref*1.018**elapsed*(1+.025*np.cos(2*np.pi*pd.Timestamp(w).dayofyear/365.25))
                ma=macro_lu_week[w]; we=weather_lu[(w,r)]
                p={'holiday':({'KitKat':.16,'Munch':.105,'Milkybar':.125}[b]*flags['diwali']+
                              .045*flags['diwali_pre_1wk']+.022*flags['diwali_pre_2wk']+.01*flags['diwali_post_1wk']+
                              .023*flags['christmas']+{'KitKat':.045,'Munch':.018,'Milkybar':.025}[b]*flags['valentines_day']+
                              .012*flags['holi']+.018*flags['dussehra']+.008*flags['republic_day']+
                              .008*flags['independence_day']+.01*flags['new_year']+.004*flags['womens_day']),
                   'temperature':-.0045*(we['temperature_c']-25),
                   'rainfall':-.000055*(we['rainfall_mm']-20),
                   'income':.22*(ma['consumer_income_index']/100-1),
                   'inflation':-.003*(ma['inflation']-5.2),
                   'unemployment':-.005*(ma['unemployment_rate']-6.8),
                   'relative_price':-.85*(ratio-1),
                   'numeric_distribution':.12*(nd-.45),
                   'weighted_distribution':.35*(wd-.65)}
                props[(w,r,b)]=p; context[(w,r,b)]=1+sum(p.values()); price_lu[(w,r,b)]=net_price
    base_observed=pd.DataFrame(observed)

    contributions=[]; parameters=[]; own={}
    for r in REGIONS:
        for b in BRANDS:
            for v in vids:
                series=med[(med.region==r)&(med.brand==b)&(med.vehicle_id==v)].sort_values('week')
                rho=DECAY[v]; a=0.; adstock=[]
                for x in series.model_exposure:
                    a=float(x)+rho*a; adstock.append(a)
                positive=np.array(adstock)[np.array(adstock)>0]
                ec=float(np.median(positive)*rng.uniform(.80,1.15))
                s=scale_lu[(r,b,v)]; amplitude=s['reference_neutral_baseline_kg']*s['amplitude_fraction_of_reference_baseline']*7/30.4375
                slope=s['hill_slope']; channel=series.iloc[0].media_channel; alpha=ALPHA[channel]
                parameters.append({'region':r,'brand':b,'media_channel':channel,'vehicle_id':v,'weekly_adstock_decay':rho,
                                   'half_saturation_exposure':ec,'hill_slope':slope,'usual_media_saturation_max_kg':amplitude,
                                   'context_alpha':alpha})
                for row,a in zip(series.itertuples(index=False),adstock):
                    if row.week<iso(FIRST): continue
                    fraction=a**slope/(a**slope+ec**slope) if a>0 else 0.
                    usual=amplitude*fraction; adjusted=usual*context[(row.week,r,b)]**alpha
                    own[(row.week,r,b)]=own.get((row.week,r,b),0.)+adjusted
                    contributions.append({'week':row.week,'region':r,'brand':b,'vehicle_id':v,'adstocked_exposure':a,
                                          'usual_media_volume_kg':usual,'context_interaction_volume_kg':adjusted-usual,
                                          'adjusted_media_volume_kg':adjusted})
    truth=[]; noise_state={(r,b):0. for r in REGIONS for b in BRANDS}
    for row in base_observed.itertuples(index=False):
        key=(row.week,row.region,row.brand); base=neutral[key]
        direct={k:base*v for k,v in props[key].items()}
        expected=base+sum(direct.values())+own[key]
        noise_state[(row.region,row.brand)]=.35*noise_state[(row.region,row.brand)]+rng.normal(0,.035)
        noise=base*noise_state[(row.region,row.brand)]
        truth.append({'week':row.week,'region':row.region,'brand':row.brand,'neutral_baseline_kg':base,
                      **{f'direct_{k}_kg':v for k,v in direct.items()},'external_context_factor':context[key],
                      'adjusted_own_media_volume_kg':own[key],'expected_volume_kg':expected,
                      'noise_kg':noise,'volume_kg':expected+noise})
    truth=pd.DataFrame(truth)
    outcome=base_observed.merge(truth[keys+['volume_kg']],on=keys,validate='one_to_one')
    outcome['net_revenue_inr']=outcome.volume_kg*outcome.net_realization_inr_per_kg
    outcome['is_synthetic']=True
    outcome=outcome[keys+['volume_kg','net_revenue_inr','numeric_distribution','weighted_distribution',
                          'price_index_comp','net_realization_inr_per_kg','is_synthetic']]
    write(outcome,'data/volume_nr.csv')
    write(truth,'ground_truth/decomposition_weekly.csv')
    write(pd.DataFrame(parameters),'ground_truth/media_parameters.csv')
    write(pd.DataFrame(contributions),'ground_truth/media_contributions_weekly.csv')

    # Preserve a separate contract ledger. A payment is never used as exposure.
    contracts=pd.read_csv(inputs/'contracts_seed.csv')
    payments=pd.read_csv(inputs/'contract_payments_seed.csv')
    deliveries=pd.read_csv(inputs/'monthly_contract_delivery_seed.csv')
    delivery_rows=[]
    for row in deliveries.itertuples(index=False):
        days,labels=cache.get(row.month,(None,None))
        if days is None:
            t=pd.Timestamp(row.month); days=pd.date_range(t,t+pd.offsets.MonthEnd(0),freq='D')
            labels=np.array([iso(sat(d)) for d in days])
        for w in np.unique(labels):
            delivery_rows.append({'contract_id':row.contract_id,'week':w,'region':row.region,'brand':row.brand,
                                  'vehicle_id':row.vehicle_id,'delivered_spend_inr':row.delivered_cost_inr*int((labels==w).sum())/len(days)})
    dw=pd.DataFrame(delivery_rows).groupby(['contract_id']+keys+['vehicle_id'],as_index=False).delivered_spend_inr.sum()
    dw['delivery_status']=np.where(dw.week<=iso(LAST),'simulated_historical','planned_committed')
    write(contracts,'data/media_contracts.csv'); write(payments,'data/contract_payments.csv')
    write(dw,'data/contract_delivery_weekly.csv')

    # Enforce source grains during assembly; pivot media before joining to Y.
    ready=outcome.merge(holiday_source,on='week',validate='many_to_one')
    ready=ready.merge(macro[['week','consumer_income_index','cpi_index','inflation','unemployment_rate']],on='week',validate='many_to_one')
    ready=ready.merge(weather.drop(columns='is_synthetic'),on=['week','region'],validate='many_to_one')
    wide=history_investment.pivot(index=keys,columns='vehicle_id',values='inr_spend')
    wide.columns=[f'inr_spend__{v}' for v in wide.columns]
    ready=ready.merge(wide.reset_index(),on=keys,validate='one_to_one')
    write(ready,'data/assembled_weekly.csv')

    checks={}
    def check(name,ok):
        checks[name]=bool(ok)
        if not ok: raise AssertionError(name)
    check('253_saturday_week_labels',len(WEEKS)==253 and (pd.to_datetime(outcome.week).dt.dayofweek==5).all())
    check('first_full_week_starts_2021_12_26',week_calendar.loc[week_calendar.week==iso(FIRST),'week_start'].iloc[0]=='2021-12-26')
    check('3036_unique_volume_rows',len(outcome)==3036 and not outcome.duplicated(keys).any())
    check('36432_unique_media_rows',len(history_media)==36432 and not history_media.duplicated(keys+['vehicle_id']).any())
    check('investment_contains_only_spend_measure',set(history_investment.columns)==set(investment_cols))
    check('assembled_spend_matches_long_table',np.isclose(ready.filter(like='inr_spend__').to_numpy().sum(),history_investment.inr_spend.sum()))
    check('253_holiday_rows',len(holiday_source)==253 and not holiday_source.duplicated('week').any())
    check('holidays_binary',holiday_source[holiday_features].isin([0,1]).all().all())
    check('1012_regional_weather_rows',len(weather)==1012 and not weather.duplicated(['week','region']).any())
    check('253_national_macro_rows',len(macro)==253 and not macro.duplicated('week').any())
    check('volume_not_repeated_across_media',len(ready)==len(outcome))
    check('net_revenue_matches_volume_x_net_price',np.allclose(outcome.net_revenue_inr,outcome.volume_kg*outcome.net_realization_inr_per_kg))
    check('positive_volume_context_prices',(outcome.volume_kg>0).all() and (truth.external_context_factor>0).all() and (outcome.net_realization_inr_per_kg>0).all())
    check('distribution_bounded',((outcome.numeric_distribution>=0)&(outcome.weighted_distribution<=1)&(outcome.weighted_distribution>=outcome.numeric_distribution)).all())
    check('monthly_media_seed_totals_preserved',all(monthly_checks))
    check('spend_split_reconciles',np.allclose(med.inr_spend,med.committed_spend_inr+med.discretionary_spend_inr))
    check('nonnegative_media',(med[['inr_spend','impressions','model_exposure','committed_spend_inr','discretionary_spend_inr']]>=0).all().all())
    actual=dw.groupby('contract_id').delivered_spend_inr.sum().reindex(contracts.contract_id)
    check('weekly_contracts_reconcile_to_full_deals',np.allclose(actual,contracts.contract_value_inr))
    dc=dw.groupby(keys+['vehicle_id']).delivered_spend_inr.sum()
    mc=med.set_index(keys+['vehicle_id']).committed_spend_inr
    check('weekly_delivered_commitments_match_media',np.allclose(dc.reindex(mc.index,fill_value=0),mc))
    cash=payments.groupby('contract_id').cash_payment_inr.sum().reindex(contracts.contract_id)
    check('cash_totals_reconcile_to_deals',np.allclose(cash,contracts.contract_value_inr))
    direct_cols=[c for c in truth if c.startswith('direct_')]
    check('truth_reconstructs_weekly_volume',np.allclose(truth.neutral_baseline_kg+truth[direct_cols].sum(axis=1)+truth.adjusted_own_media_volume_kg+truth.noise_kg,truth.volume_kg))
    check('no_halo_or_cannibalization_in_generator',not any('cross_brand' in c or 'halo' in c or 'cannibal' in c for c in truth.columns))
    check('no_truth_predictors_in_assembled_table',not any(c in ready for c in ['external_context_factor','noise_kg','expected_volume_kg']))
    check('assembled_table_has_no_missing_values',not ready.isna().any().any())
    check('weekly_warmup_26_periods',med.loc[med.week<iso(FIRST),'week'].nunique()==26)

    check('retained_spend_matches_monthly_audit',np.isclose(med.inr_spend.sum(),sum(x['retained_history_and_warmup_spend_inr'] for x in monthly_audit)))
    row_counts={name:len(df) for name,df in [('volume_nr',outcome),('media_investment',history_investment),
                ('media_exposure',history_exposure),('media_delivery_details',history_delivery),
                ('holidays',holiday_source),('macro',macro),('weather',weather),('assembled_weekly',ready),
                ('media_warmup',warmup),('media_exposure_warmup',warmup)]}
    manifest={'all_business_values_synthetic':True,'seed':SEED,'week_definition':'Sunday through Saturday, labelled by Saturday',
              'first_week':iso(FIRST),'first_week_start':'2021-12-26','last_week':iso(LAST),'week_count':253,
              'halo_and_cannibalization':False,'row_counts':row_counts,'brands':BRANDS,'regions':REGIONS,
              'media_channels':list(ALPHA),'vehicle_count':12,'context_alpha_by_channel':ALPHA,
              'investment_definition':'Unweighted delivered media spend in nominal INR; inr_spend is the only investment measure.',
              'monthly_to_weekly_spend_method':'Constant daily rate within each source month, summed into full Sunday-Saturday weeks.',
              'processing_stage':'Weekly synthetic source tables and an untransformed join only; feature engineering and model fitting are pending.',
              'optimization':'Annual mix allocation; preserve supplied weekly profiles; lock booked commitments.',
              'checks':checks,'note':'Dataset and simulator only. Bayesian model and optimizer are not fitted/implemented.'}
    (ROOT/'metadata/manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    write_documentation(ready,outcome,history_investment,history_exposure,history_delivery,holiday_source,macro,weather)
    (ROOT/'requirements.txt').write_text('numpy=='+np.__version__+'\npandas=='+pd.__version__+'\n',encoding='utf-8')
    summary=outcome.groupby('brand',as_index=False)[['volume_kg','net_revenue_inr']].sum()
    summary=summary.merge(history_media.groupby('brand',as_index=False).inr_spend.sum(),on='brand')
    write(summary,'summaries/brand_totals.csv')
    files=sorted(p for p in ROOT.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.name!='file_hashes.json')
    hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    (ROOT/'metadata/file_hashes.json').write_text(json.dumps(hashes,indent=2),encoding='utf-8')
    archive=ROOT.parent/'nestle_confectionery_weekly_v2.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for p in sorted(ROOT.rglob('*')):
            if p.is_file() and '__pycache__' not in p.parts:
                item=zipfile.ZipInfo(str(Path(ROOT.name)/p.relative_to(ROOT)),date_time=(2026,11,28,0,0,0))
                item.compress_type=zipfile.ZIP_DEFLATED; z.writestr(item,p.read_bytes())
    print(json.dumps({'archive':str(archive),'checks_passed':len(checks),'row_counts':row_counts,'columns':len(ready.columns)},indent=2))


def write_documentation(ready,volume,media,exposure,delivery,holidays,macro,weather):
    text='''# Weekly synthetic confectionery data — v2

**All business observations, investments, exposures, macro/weather observations, prices and contracts are synthetic. These are not actual Nestle data or vendor quotes.** The calendar uses chosen real event dates; effect sizes are invented. This weekly edition supersedes the monthly modelling scope and contains **no halo or cannibalization**.

## Calendar and scope

- 253 complete Sunday–Saturday weeks, labelled by Saturday: 1 January 2022 through 31 October 2026 inclusive.
- The first full week includes **26–31 December 2021**, ending 1 January 2022. No one-day partial week is included.
- Three brands: KitKat, Munch, Milkybar. Four proposed regions: North, South, East, West. Five media channels and twelve vehicles, with Facebook/Instagram combined as Meta.
- No sales-channel dimension. Media channel is an input classification, not an observed sales-outcome dimension.
- Historical volume outcomes are generated afresh at weekly frequency. The old monthly target, its residuals and its cross-brand effects are not interpolated into weekly outcomes.

## Recommended file architecture

| File | Unique key | Contents |
|---|---|---|
| data/volume_nr.csv | week, region, brand | volume_kg, net_revenue_inr, numeric_distribution, weighted_distribution, price_index_comp, net_realization_inr_per_kg |
| data/media_investment.csv | week, region, brand, vehicle_id | media_channel, vehicle, inr_spend; investment is simply the unweighted spend in INR |
| data/media_exposure.csv | week, region, brand, vehicle_id | Separate optional impressions, GRPs and native exposure units |
| data/media_delivery_details.csv | week, region, brand, vehicle_id | Separate optional buying scope, booked/flexible cost components and contract references |
| data/holidays.csv | week | Binary calendar flags and separate binary pre/post-Diwali flags; national/common calendar broadcast at join time |
| data/macro.csv | week, country | Derived national weekly macro levels; source frequency and mapping are explicit |
| data/macro_monthly_source.csv | month, country | Original synthetic monthly macro reference periods |
| data/weather.csv | week, region | Weekly average temperature and total rainfall |
| data/assembled_weekly.csv | week, region, brand | Convenience join of observed inputs and 12 spend columns; 3,036 rows; not a final feature matrix |
| data/media_warmup.csv | week, region, brand, vehicle_id | 26 media-only weeks before the target period, for carryover initialization |
| data/media_exposure_warmup.csv | week, region, brand, vehicle_id | Matching optional prehistory exposure observations |
| data/media_contracts.csv | contract_id | One synthetic agreement per row; count national contract value once |
| data/contract_delivery_weekly.csv | contract_id, week, region, brand, vehicle_id | Weekly delivered/committed cost with boundary weeks handled by calendar-day allocation |
| data/contract_payments.csv | contract_id, payment_date | Cash payments, kept separate from ad delivery |

Metadata includes the full 36-state/UT region lookup, vehicle/channel lookup, week calendar, event dates, synthetic TV audience assumptions, data dictionary and integrity checks. The region map is our working grouping, not an official company territory map.

## Starting point for our next session

Use the five main source tables: volume_nr.csv, media_investment.csv, holidays.csv, macro.csv and weather.csv. Investment is just inr_spend; there are no investment weights, scores or weighted budgets. Exposures and delivery/contract information are separate supporting tables.

assembled_weekly.csv is an untransformed convenience join. No scaling, log transforms, lag features, adstock features, saturation features, imputation, feature selection or train/test split has been applied. Basic generation checks are recorded, but exploratory validation and feature design are the next work stage. The generator's private simulated response mechanism is not a fitted feature pipeline.

Choose volume_kg or net_revenue_inr as the outcome during preprocessing. net_revenue_inr is calculated from volume_kg and net realization: never use one outcome to predict the other as a contemporaneous feature. Ground-truth and generator-input files are not candidate training features.

## Why outcome rows do not contain media_channel

We observe one consumer sales total for each week-region-brand. The model estimates how multiple media vehicles explain that total. Repeating it once for each channel would duplicate the outcome and could multiply total volume/revenue in joins. Channel-level decomposition and ROI are derived reporting views. Media channel is functionally determined by vehicle_id in the lookup.

There is no requirement that every source file has identical keys. Join national holidays/macro many-to-one by week, weather many-to-one by week-region, and pivot media to one row per week-region-brand before joining it to volume. The assembly enforces these key cardinalities. Copying shared covariates to outcome rows does not create independent national macro or holiday observations for each brand/region.

## Definitions and units

- week always means the Saturday **week-ending date**, YYYY-MM-DD; week_start is in the calendar lookup.
- volume_kg is consumer sell-out in kg; fractional values represent aggregated weight.
- net_revenue_inr is synthetic **company-net-revenue-equivalent consumer demand**, equal to volume_kg × company net realization per kg. It is not consumer retail MRP or a claim of same-week booked shipment revenue. No sell-in target is included.
- Distribution values are fractions 0–1, not percentages 0–100. They are levels, never spread/summed across vehicles.
- price_index_comp = comparable own price / comparable competitor reference price; it is dimensionless. Both prices use a compatible synthetic net-price basis.
- Macro inflation and unemployment_rate are percentage-point levels, e.g. 5.2 means 5.2%, not 0.052. CPI and income are indices. A rate/index must not be divided by the number of weeks.
- temperature_c is a weekly mean; rainfall_mm is a weekly total. Neither is duplicated as a media investment.

## Exposure handling

Digital media has synthetic platform impressions. TV includes synthetic GRPs, with an additional estimated impression count derived as GRPs/100 × a declared **synthetic** regional audience universe. Outdoor impressions are explicitly estimated. These offline counts are not asserted to be measured impressions. `impressions_estimated` and `impressions_method` document the distinction.

`model_exposure` uses GRPs for TV and impressions for the other vehicles; exposure_unit identifies which. The initial model should choose one advertising input per vehicle, not count spend, impressions and GRPs as three separate marketing effects. Spend is retained for monetary allocation/ROI, with a documented spend-to-exposure conversion. Do not sum GRPs and impressions. Choose either TV GRPs or its derived impression series, not both.

## Replication versus allocation

**Shared levels/flags:** national calendar features are stored once per week and joined across brands/regions. Monthly macro levels are mapped to weekly reference periods using the seven days' month memberships: a week wholly within a month repeats that month's level; a boundary week is a weighted mean. This is a derived historical covariate, not a new weekly economic release. The original monthly reference is preserved. Future planning would use forecast/known-as-of macro assumptions rather than assume future realized values are known.

**Additive investments:** each synthetic monthly spend is divided by its calendar-day count and summed into Saturday-ending weeks. This is a constant daily rate, with no campaign weighting. Exposure seeds use the same calendar-day mapping. Monthly total spend and exposure are preserved before the requested week window is selected; summaries/monthly_to_weekly_reconciliation.csv records the reconciliation, including any amounts outside the retained history/warmup window. These weekly inputs are constructed synthetic values, not recovered real weekly buying observations. Quarter/month boundaries can cut through weeks; reconcile full contracts using their actual delivery dates/schedules, not simply the quarter of a week-ending label.

**National purchases:** national TV/streaming package costs have one agreement value. Regional measurement rows sum back to it using declared scenario shares. Those shares do not establish independent regional purchasing freedom. Mixed vehicles such as Amazon can also contain a locked national retainer plus flexible regional activity; national_allocated_committed_spend_inr identifies that component.

**Missing observations:** the synthetic base has complete requested keys. Zero spend means no activity; unknown/missing source values should not silently be converted to zero in later real-data work.

## Calendar design

Flags include new_year, republic_day, valentines_day, womens_day, independence_day, gandhi_jayanti, christmas, holi, dussehra and diwali. Valentine's/Women's Day are commercial observances, not labelled public office holidays. Each primary flag is one only for the week containing the chosen event date. Separate diwali_pre_1wk, diwali_pre_2wk and diwali_post_1wk fields represent shopping-window hypotheses without redefining the holiday date. Region/brand holiday effect sizes may differ even when the date flag is shared.

The draft uses common Holi/Dussehra/Diwali anchors and does not attempt all local observance variations or an exhaustive India festival calendar. metadata/holiday_dates.csv lists the chosen dates. Adding region-specific calendars later would change the holiday key to week-region, without requiring brand/channel duplicates.

## Weekly outcome mechanism

    adstock[t] = exposure[t] + rho_vehicle * adstock[t-1]
    usual_media_v[t] = amplitude_kg_v * Hill(adstock_v[t])
    E[t] = sum(signed proportional non-media effects relative to the same neutral baseline)
    adjusted_media_v[t] = usual_media_v[t] * (1 + E[t])^alpha_channel
    volume[t] = neutral_baseline[t] * (1 + E[t]) + sum(adjusted_media_v[t]) + residual[t]

Weekly carryover coefficients are explicitly defined in generate_weekly.py; monthly decay values are not reused unchanged. Alpha is above one and shared at media-channel level. Context factors are positive. The observed growth rate of Y is never used as an input multiplier. The baseline has modest trend/seasonality, non-media variables have declared signed effects, and residuals have mild serial dependence.

There are **no cross-brand terms**: one brand's generated volume does not depend on another brand's advertising or volume. Shared input conditions/brand learning are conceptually distinct from halo. Ground-truth files contain parameters and exact contributions for later checks only; none are predictors in assembled_weekly.csv. Generator seed inputs are included for reproducibility and are also not model training tables.

## Optimization scope

The change to weekly modelling does not authorize shifting budget between weeks. Annual region/brand/media totals can change while a supplied weekly delivery/spending profile is preserved. Booked contract delivery remains locked. In a vehicle with a committed and discretionary component, preserve booked cost and scale the discretionary component's supplied weekly profile. National package scope remains binding. No fitted Bayesian model or optimizer is included in this data revision.

## Reproduction

Run `python generate_weekly.py` with numpy and pandas. The archive includes fixed monthly synthetic driver seeds in generator_inputs. Those seeds supply input levels and investment envelopes only; weekly targets are newly simulated without cross-brand effects. The 26-week prehistory contains media inputs only, not additional target outcomes. metadata/manifest.json lists completed checks and row counts. The prior monthly archive is preserved separately and is not the current modelling dataset.

## Reference sources

- MMM input dimensions and weekly grain: https://developers.google.com/meridian/docs/pre-modeling/collect-data
- Media prehistory for adstock: https://developers.google.com/meridian/docs/advanced-modeling/input-data
- 2022 calendar: https://www.lpsc.gov.in/holidaysBangalore2022.html
- 2023 calendar: https://www.lpsc.gov.in/holidaysBangalore2023.html
- 2024 calendar: https://www.lpsc.gov.in/holidaysBangalore2024.html
- 2025 calendar: https://www.lpsc.gov.in/holidaysBangalore2025.html
- 2026 calendar: https://www.iirs.gov.in/holidaycalender

Calendar sources support event dates, not the invented business effect sizes. All numerical business scales and platform buying arrangements remain illustrative.
'''
    (ROOT/'README.md').write_text(text,encoding='utf-8')
    exact={
        'week':'Saturday week-ending date, YYYY-MM-DD; full Sunday-Saturday period.',
        'region':'Proposed India planning region; lookup covers all states/UTs.',
        'brand':'Selected hypothetical Nestle confectionery brand.',
        'volume_kg':'Observed synthetic consumer sell-out target, in kg.',
        'net_revenue_inr':'Target-related company-net-revenue-equivalent demand, INR; not MRP or booked shipment revenue.',
        'net_realization_inr_per_kg':'Synthetic company net realization per kg; net_revenue_inr / volume_kg.',
        'numeric_distribution':'Outlet coverage fraction, 0-1.',
        'weighted_distribution':'Category-sales-weighted outlet coverage fraction, 0-1.',
        'price_index_comp':'Comparable own price divided by competitor reference price.',
        'is_synthetic':'Always true; no actual company observations.',
        'media_channel':'Media family, e.g. Paid social; not a sales channel.',
        'vehicle_id':'Stable vehicle identifier mapping to one media_channel.',
        'vehicle':'Readable platform/buying-package label; historical aliases use canonical names.',
        'buying_scope':'National or Regional buying scope; committed national components can exist in mixed vehicles.',
        'inr_spend':'Delivered media cost in INR for the week, not cash paid that week.',
        'committed_spend_inr':'Delivered cost from booked packages, INR.',
        'discretionary_spend_inr':'Eligible flexible delivered media cost, INR.',
        'national_allocated_committed_spend_inr':'Subset of booked cost allocated from national packages.',
        'model_exposure':'GRPs for TV; impressions for online/outdoor. See exposure_unit.',
        'exposure_unit':'Unit for model_exposure; unlike units are never added.',
        'contract_ids':'Pipe-separated synthetic contracts contributing delivery in this week.',
        'grps':'Synthetic TV gross rating points; zero for non-TV.',
        'impressions':'Synthetic platform impressions or labelled offline estimate.',
        'impressions_estimated':'True for TV/outdoor derived estimates; all observations remain synthetic.',
        'impressions_method':'Method/assumption used to produce the synthetic impression field.',
        'country':'India; national macro is one shared covariate, not independent regional measurements.',
        'consumer_income_index':'Synthetic consumer income level index.',
        'cpi_index':'Synthetic consumer-price index level.',
        'inflation':'Synthetic year-on-year inflation rate in percentage points.',
        'unemployment_rate':'Synthetic unemployment rate in percentage points.',
        'source_months':'Monthly reference periods contributing calendar days to this week.',
        'mapping_method':'Explicit mapping from monthly source levels to the weekly historical covariate.',
        'temperature_c':'Weekly mean synthetic regional temperature, Celsius.',
        'rainfall_mm':'Weekly total synthetic regional rainfall, millimetres.'}
    rows=[]
    for table,df in [('volume_nr',volume),('media_investment',media),('media_exposure',exposure),
                     ('media_delivery_details',delivery),('holidays',holidays),('macro',macro),
                     ('weather',weather),('assembled_weekly',ready)]:
        for c in df:
            description=exact.get(c)
            if c.startswith('inr_spend__'): description='Delivered cost in INR for '+c.split('__')[1]+'.'
            elif c.startswith('model_exposure__'): description='Exposure for '+c.split('__')[1]+'; vehicle lookup supplies units.'
            elif c in [*FIXED,*MOVABLE,'diwali_pre_1wk','diwali_pre_2wk','diwali_post_1wk']:
                description='Binary weekly calendar/shopping-window flag; see holiday_dates.csv and README.'
            if description is None: raise AssertionError(f'Missing dictionary entry: {c}')
            rows.append({'table':table,'column':c,'dtype':str(df[c].dtype),'description':description})
    write(pd.DataFrame(rows),'metadata/data_dictionary.csv')


if __name__=='__main__':
    main()
