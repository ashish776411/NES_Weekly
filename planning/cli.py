"""Simulation and optimization command line entry points."""
import argparse
import json
from pathlib import Path

from .data import DEFAULT_INPUTS, PlanningData
from .simulation import PlanProblem
from .optimizer import maximize
from .reporting import write_comparison


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['simulate', 'optimize'])
    parser.add_argument('--inputs', default=str(DEFAULT_INPUTS), help='Planning input folder')
    parser.add_argument('--model-run', help='Optional converged MAP run; default is bundled model_bundle')
    parser.add_argument('--out', help='Separate output folder')
    options = parser.add_mutually_exclusive_group()
    options.add_argument('--plan', help='Candidate CSV: week, lever_id, spend_inr (or planned_spend_inr)')
    options.add_argument('--workbook', help='Supplied review workbook; imports literal weekly spends and future features')
    parser.add_argument('--future-features', help='Alternative full future_features.csv; cannot be combined with --workbook')
    parser.add_argument('--maxiter', type=int, default=3000)
    parser.add_argument('--relative-gap', type=float, default=1e-5)
    parser.add_argument('--absolute-gap-inr', type=float, default=100.)
    args = parser.parse_args(argv)
    if args.workbook and args.future_features:
        parser.error('--workbook already supplies future features')
    try:
        data = PlanningData(args.inputs, args.model_run, args.future_features)
        if args.workbook:
            from .workbook import read_review_workbook
            plan, features = read_review_workbook(args.workbook, data)
            data.set_features(features)
            start = data.candidate(frame=plan)
        else:
            start = data.candidate(args.plan)
        checks = data.check(start)
        if not checks['feasible']:
            raise ValueError(f'Candidate violates constraints: {checks}')
        problem = PlanProblem(data)
        solver = None
        if args.command == 'optimize':
            def progress(row):
                if row['iteration'] % 100 == 0:
                    print(f"Iteration {row['iteration']}: incremental NR INR {row['incremental_nr_inr']:,.0f}; global gap {row['relative_gap']:.3g}", flush=True)
            start, solver = maximize(problem, start, args.maxiter, args.relative_gap, args.absolute_gap_inr, progress)
        out = Path(args.out or (args.command+'_results'))
        result = write_comparison(problem, start, out, 'optimized' if args.command == 'optimize' else 'scenario', solver,
                                  [args.plan, args.workbook, args.future_features])
        selected = result['optimized' if args.command == 'optimize' else 'scenario']
        print(json.dumps({'output': str(out.resolve()), 'spend_inr': selected['spend_inr'],
                          'predicted_incremental_nr_inr': selected['predicted_incremental_nr_inr'],
                          'revenue_roas': selected['revenue_roas'], 'nr_lift_pct': result['predicted_nr_lift_pct'],
                          'constraints': selected['constraints'], 'solver_success': solver['success'] if solver else None}, indent=2))
        return 0 if solver is None or solver['success'] else 2
    except (ValueError, KeyError, FileNotFoundError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    raise SystemExit(main())
