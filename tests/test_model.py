"""Run with: python -m unittest discover -s tests -v"""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from model import SpendMMM
from reporting import attribute


def small_model():
    rng=np.random.default_rng(42)
    t,b,r,v,f=12,2,2,3,2
    data={"y":rng.uniform(80,130,(t,b,r)),"x":rng.normal(0,.3,(t,b,r,f)),
          "spend":rng.uniform(.2,2,(t+3,b,r,v)),"time":np.arange(t)/52,
          "fourier":np.column_stack([np.sin(np.arange(t)/8),np.cos(np.arange(t)/8)])}
    meta={"channels":["Social","Video"],"channel_index":[0,1,1],"n_warmup":3,"n_train":8,
          "config":{"regional_pooling_sd":.4,"gamma_prior_sd":.15,"seed":42},
          "brands":["a","b"],"regions":["n","s"],"vehicles":["v1","v2","v3"]}
    return SpendMMM(data,meta)


class ModelTests(unittest.TestCase):
    def test_analytical_gradient_matches_finite_differences_every_parameter(self):
        model=small_model()
        theta=model.prior_mean+np.random.default_rng(13).normal(0,.02,model.layout.size)*model.prior_sd
        _,gradient=model.objective(theta)
        for i in range(len(theta)):
            plus,minus=theta.copy(),theta.copy()
            plus[i]+=1e-5;minus[i]-=1e-5
            numeric=(model.objective(plus)[0]-model.objective(minus)[0])/2e-5
            self.assertLess(abs(numeric-gradient[i])/(1+abs(numeric)),2e-5,f"parameter {i}")

    def test_predictions_follow_exact_agreed_equation(self):
        model=small_model()
        out=model.forward(model.prior_mean)
        direct=out["baseline"]*out["context"]+out["context"]**out["alpha"]*out["usual"].sum(axis=-1)
        np.testing.assert_allclose(out["mu"],direct,rtol=1e-13)
        self.assertGreater(out["alpha"],0)
        self.assertLess(out["alpha"],1)

    def test_signed_attribution_reconciles_both_conventions(self):
        model=small_model()
        theta=model.prior_mean.copy()
        theta[model.layout.slices["gamma"]]=[.3,-.4,.1,-.2]
        out=model.forward(theta)
        a=attribute(out)
        np.testing.assert_allclose(out["baseline"]+a["allocated_baseline"].sum(-1)+out["media"].sum(-1),out["mu"],rtol=1e-12)
        np.testing.assert_allclose(out["baseline"]+a["allocated_total"].sum(-1)+out["usual"].sum(-1),out["mu"],rtol=1e-12)
        self.assertTrue((a["allocated_baseline"]<0).any())
        self.assertTrue((a["allocated_baseline"]>0).any())
        for f in range(model.F):
            changed=deepcopy(model.data)
            changed["x"][...,f]=0
            alternate=SpendMMM(changed,model.meta)
            effect=out["mu"]-alternate.forward(theta)["mu"]
            np.testing.assert_allclose(a["counterfactual_total"][...,f],effect,atol=1e-10)

    def test_cancelling_feature_effects_are_finite_and_signed(self):
        model=small_model()
        model.data["x"][...,0]=1
        model.data["x"][...,1]=-1
        theta=model.prior_mean.copy()
        theta[model.layout.slices["gamma"]]=.2
        out=model.forward(theta)
        allocation=attribute(out)
        self.assertTrue(np.isfinite(allocation["allocated_total"]).all())
        np.testing.assert_allclose(allocation["allocated_total"].sum(-1),0,atol=1e-12)
        self.assertTrue((allocation["allocated_total"][...,0]>0).all())
        self.assertTrue((allocation["allocated_total"][...,1]<0).all())

    def test_unit_change_with_matching_K_preserves_predictions(self):
        model=small_model()
        theta=model.prior_mean.copy()
        expected=model.forward(theta)["mu"]
        changed=deepcopy(model.data)
        changed["spend"]*=100000
        other=SpendMMM(changed,model.meta)
        theta[model.layout.slices["log_K"]]+=np.log(100000)
        np.testing.assert_allclose(other.forward(theta)["mu"],expected,rtol=1e-12)

    def test_future_data_cannot_change_training_priors_or_predictions(self):
        model=small_model()
        changed=deepcopy(model.data)
        n=model.train
        changed["y"][n:]*=100
        changed["x"][n:]+=10
        changed["spend"][model.warmup+n:]*=100
        other=SpendMMM(changed,model.meta)
        np.testing.assert_array_equal(model.prior_mean,other.prior_mean)
        np.testing.assert_array_equal(model.prior_sd,other.prior_sd)
        np.testing.assert_allclose(model.forward(model.prior_mean)["mu"][:n],other.forward(other.prior_mean)["mu"][:n])

    def test_response_increases_with_strictly_diminishing_returns(self):
        model=small_model()
        out=model.forward(model.prior_mean)
        beta,k=out["beta"][0,0,0],out["K"][0,0]
        a=np.linspace(0,5*k,101)
        response=beta*a/(k+a)
        self.assertEqual(response[0],0)
        self.assertTrue((np.diff(response)>0).all())
        self.assertTrue((np.diff(response,2)<0).all())
        self.assertAlmostEqual(beta*k/(k+k),beta/2)

    def test_zero_current_spend_can_have_positive_carryover(self):
        model=small_model()
        model.data["spend"][model.warmup:]=0
        out=model.forward(model.prior_mean)
        self.assertTrue((out["usual"]>0).all())
        self.assertTrue((out["usual"][1:]<out["usual"][:-1]).all())


if __name__=="__main__":
    unittest.main()
