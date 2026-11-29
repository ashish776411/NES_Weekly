"""Data-contract and training-only preprocessing tests; no external dataset needed."""
from copy import deepcopy
import io
from pathlib import Path
import sys
import tempfile
import unittest
import zipfile

import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from data_pipeline import HOLIDAYS,prepare,read_sources,validate_sources


def fixture():
    weeks=pd.date_range("2022-01-01",periods=110,freq="W-SAT").strftime("%Y-%m-%d")
    warm=pd.date_range(end=pd.Timestamp(weeks[0])-pd.Timedelta(weeks=1),periods=4,freq="W-SAT").strftime("%Y-%m-%d")
    n=len(weeks)
    sales=pd.DataFrame({"week":weeks,"brand":"a","region":"n","volume_kg":10000+np.arange(n),
                        "price_index_comp":1+np.sin(np.arange(n))*.1,"numeric_distribution":.5,
                        "weighted_distribution":.7,"net_realization_inr_per_kg":300})
    def media(labels):
        return pd.DataFrame({"week":labels,"brand":"a","region":"n","vehicle_id":"meta",
                             "media_channel":"Paid social","inr_spend":100000.})
    holidays=pd.DataFrame({"week":weeks,**{name:np.zeros(n,dtype=int) for name in HOLIDAYS}})
    macro=pd.DataFrame({"week":weeks,"country":"India","consumer_income_index":100+np.arange(n)*.1,
                        "inflation":5.,"unemployment_rate":6.})
    weather=pd.DataFrame({"week":weeks,"region":"n","temperature_c":20+np.arange(n)*.1,"rainfall_mm":10.})
    lookup=pd.DataFrame({"vehicle_id":["meta"],"media_channel":["Paid social"],"vehicle":["Meta"]})
    return {"data/volume_nr.csv":sales,"data/media_investment.csv":media(weeks),"data/media_warmup.csv":media(warm),
            "data/holidays.csv":holidays,"data/macro.csv":macro,"data/weather.csv":weather,
            "metadata/vehicle_lookup.csv":lookup}


def archive(path,frames):
    with zipfile.ZipFile(path,"w") as z:
        for name,df in frames.items():
            z.writestr("dataset/"+name,df.to_csv(index=False))
        # The reader must never need or parse simulator-private inputs.
        z.writestr("dataset/ground_truth/media_parameters.csv","this,is,not,a,valid,training,file")


class DataTests(unittest.TestCase):
    def test_incomplete_spend_is_not_silently_imputed(self):
        frames=fixture()
        frames["data/media_investment.csv"]=frames["data/media_investment.csv"].iloc[1:]
        with self.assertRaises(ValueError): validate_sources(frames)

    def test_duplicate_sales_fail(self):
        frames=fixture()
        df=frames["data/volume_nr.csv"]
        frames["data/volume_nr.csv"]=pd.concat([df,df.iloc[:1]])
        with self.assertRaises(ValueError): validate_sources(frames)

    def test_inconsistent_vehicle_channel_fails(self):
        frames=fixture()
        frames["data/media_investment.csv"].loc[0,"media_channel"]="TV"
        with self.assertRaises(ValueError): validate_sources(frames)

    def test_zip_and_directory_reader_and_train_only_scaling(self):
        frames=fixture()
        cfg={"features":["temperature_c","price_index_comp","diwali"],"validation_weeks":2,"test_weeks":2,
             "spend_unit_inr":100000.,"volume_unit_kg":1000.,"fourier_order":1,"seed":42}
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
            root=Path(tmp)
            archive(root/"original.zip",frames)
            read,receipt=read_sources(root/"original.zip")
            self.assertTrue(validate_sources(read)["passed"])
            self.assertTrue(all("ground_truth" not in name for name in receipt["files_read"]))
            for name,df in frames.items():
                file=root/"directory"/name
                file.parent.mkdir(parents=True,exist_ok=True)
                df.to_csv(file,index=False)
            from_directory,_=read_sources(root/"directory")
            for name in frames:
                pd.testing.assert_frame_equal(from_directory[name],read[name])
            first,meta=prepare(root/"original.zip",cfg,root/"out1")
            other=deepcopy(frames)
            other["data/weather.csv"].loc[106:,"temperature_c"]+=1000
            other["data/volume_nr.csv"].loc[106:,"volume_kg"]*=100
            archive(root/"changed.zip",other)
            second,_=prepare(root/"changed.zip",cfg,root/"out2")
            np.testing.assert_array_equal(first["centers"],second["centers"])
            np.testing.assert_array_equal(first["scales"],second["scales"])
            np.testing.assert_array_equal(first["x"][:106],second["x"][:106])
            self.assertEqual(meta["n_train"],106)
            np.testing.assert_allclose(first["x"][:106,:,:,0].mean(),0,atol=1e-12)
            np.testing.assert_array_equal(first["x"][...,2],0)


if __name__=="__main__": unittest.main()
