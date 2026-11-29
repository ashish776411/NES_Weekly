"""Command line entry point: validation, preprocessing, fitting and reporting."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from data_pipeline import load_prepared, prepare, read_sources, validate_sources
from model import SpendMMM, load_model


def main():
    if len(sys.argv) > 1 and sys.argv[1] in ['simulate', 'optimize']:
        from planning.cli import main as planning_main
        return planning_main(sys.argv[1:])
    if len(sys.argv) > 1 and sys.argv[1] == 'assistant':
        from planning.assistant import main as assistant_main
        return assistant_main(sys.argv[2:])
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=["validate","prepare","fit","report","plot","run","simulate","optimize","assistant"])
    parser.add_argument("--data",help="Path to v2.zip or the extracted dataset folder")
    parser.add_argument("--out",default="results",help="Output directory; source data is never overwritten")
    parser.add_argument("--config",default=str(Path(__file__).with_name("config.json")))
    parser.add_argument("--method",choices=["map","nuts"],default="map")
    parser.add_argument("--maxiter",type=int,default=4000)
    parser.add_argument("--starts",type=int,default=2)
    parser.add_argument("--draws",type=int,default=1000)
    parser.add_argument("--tune",type=int,default=1000)
    parser.add_argument("--chains",type=int,default=4)
    parser.add_argument("--cores",type=int,default=2)
    parser.add_argument("--report-draws",type=int,default=200)
    parser.add_argument("--brand",default="KitKat")
    parser.add_argument("--region",default="North")
    parser.add_argument("--vehicle",default="meta")
    parser.add_argument("--channel",default=None)
    args=parser.parse_args()
    out=Path(args.out)
    if args.command in ["validate","prepare","run"] and not args.data:
        parser.error("--data is required for validate, prepare and run")
    if args.command=="validate":
        frames,_=read_sources(args.data)
        print(json.dumps(validate_sources(frames),indent=2))
        return 0
    if args.command in ["prepare","run"]:
        cfg=json.loads(Path(args.config).read_text())
        data,meta=prepare(args.data,cfg,out)
        print(f"Prepared {len(meta['weeks'])} weeks; training={meta['n_train']}; no source files changed.",flush=True)
    if args.command=="prepare":
        return 0
    fit=None
    if args.command in ["fit","run"]:
        data,meta=load_prepared(out)
        model=SpendMMM(data,meta)
        if args.method=="map":
            theta,fit=model.fit_map(out,args.maxiter,args.starts)
            theta_draws=theta[None,:]
            # An earlier posterior must not silently leak into a new MAP report.
            (out/"posterior_report_draws.npz").unlink(missing_ok=True)
        else:
            from bayesian import fit_nuts
            theta_draws,fit=fit_nuts(model,out,args.draws,args.tune,args.chains,args.cores,args.report_draws)
        model.save_parameter_tables(theta_draws.mean(axis=0),out)
    if args.command in ["fit","report","plot","run"]:
        model,theta=load_model(out)
        fit=json.loads((out/"fit.json").read_text())
        if fit["posterior_sampled"]:
            with np.load(out/"posterior_report_draws.npz",allow_pickle=False) as archive:
                theta_draws=archive["theta"]
        else:
            theta_draws=theta[None,:]
        if args.command!="plot":
            from reporting import write_reports
            diagnostics=write_reports(model,theta_draws,out,"posterior" if fit["posterior_sampled"] else "MAP")
            print(json.dumps(diagnostics,indent=2),flush=True)
        from plots import response_plot,fit_plot
        plot=response_plot(model,theta_draws,out,args.brand,args.region,args.vehicle,args.channel)
        if args.command!="plot":
            fit_plot(out)
        print(f"Response plot: {plot}",flush=True)
    versions={"python":sys.version}
    import numpy,pandas,scipy,matplotlib
    versions.update({name:module.__version__ for name,module in [("numpy",numpy),("pandas",pandas),("scipy",scipy),("matplotlib",matplotlib)]})
    (out/"runtime_versions.json").write_text(json.dumps(versions,indent=2))
    code={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob("*.py")}
    (out/"code_hashes.json").write_text(json.dumps(code,indent=2))
    if fit and not fit["success"]:
        print("Fit diagnostics did not pass. Outputs are provisional; inspect fit.json before interpreting effects.",file=sys.stderr)
        return 2
    return 0


if __name__=="__main__":
    raise SystemExit(main())
