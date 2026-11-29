"""Read only the observed v2 tables; validate and prepare train-only transforms."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd

KEY = ["week", "brand", "region"]
MEDIA_KEY = KEY + ["vehicle_id"]
HOLIDAYS = ["new_year", "republic_day", "valentines_day", "womens_day",
            "independence_day", "gandhi_jayanti", "christmas", "holi",
            "dussehra", "diwali", "diwali_pre_1wk", "diwali_pre_2wk", "diwali_post_1wk"]
ALLOWED = ["data/volume_nr.csv", "data/media_investment.csv", "data/media_warmup.csv",
           "data/holidays.csv", "data/macro.csv", "data/weather.csv",
           "metadata/vehicle_lookup.csv"]
REQUIRED = {
    "data/volume_nr.csv": KEY + ["volume_kg", "price_index_comp", "numeric_distribution",
                               "weighted_distribution", "net_realization_inr_per_kg"],
    "data/media_investment.csv": MEDIA_KEY + ["media_channel", "inr_spend"],
    "data/media_warmup.csv": MEDIA_KEY + ["media_channel", "inr_spend"],
    "data/holidays.csv": ["week"] + HOLIDAYS,
    "data/macro.csv": ["week", "country", "consumer_income_index", "inflation", "unemployment_rate"],
    "data/weather.csv": ["week", "region", "temperature_c", "rainfall_mm"],
    "metadata/vehicle_lookup.csv": ["vehicle_id", "media_channel", "vehicle"]
}


def read_sources(path: str | Path) -> tuple[dict, dict]:
    """Accept any archive filename or the extracted v2 directory, without extracting ZIPs.

    Only the explicit observed-file allowlist is opened. In particular, neither
    ground_truth nor generator_inputs is ever read by the training pipeline.
    """
    path = Path(path).expanduser().resolve()
    frames, hashes = {}, {}
    if path.is_file() and zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            anchors = [n for n in archive.namelist() if n.endswith("data/volume_nr.csv")]
            if len(anchors) != 1:
                raise ValueError("ZIP must contain exactly one data/volume_nr.csv dataset.")
            prefix = anchors[0][:-len("data/volume_nr.csv")]
            for name in ALLOWED:
                info = archive.getinfo(prefix + name)
                if info.file_size > 200_000_000:
                    raise ValueError(f"Unexpectedly large source: {name}")
                raw = archive.read(info)
                hashes[name] = hashlib.sha256(raw).hexdigest()
                frames[name] = pd.read_csv(io.BytesIO(raw))
    elif path.is_dir():
        if not (path / "data/volume_nr.csv").exists():
            roots = list(path.glob("*/data/volume_nr.csv"))
            if len(roots) != 1:
                raise ValueError("Point --data to the v2 ZIP or extracted dataset directory.")
            path = roots[0].parents[1]
        for name in ALLOWED:
            raw = (path / name).read_bytes()
            hashes[name] = hashlib.sha256(raw).hexdigest()
            frames[name] = pd.read_csv(io.BytesIO(raw))
    else:
        raise FileNotFoundError(path)
    return frames, {"source": str(path), "sha256": hashes, "files_read": ALLOWED}


def validate_sources(frames: dict) -> dict:
    """Fail on ambiguous joins, missing values or incomplete media panels; never impute."""
    report = {"passed": False, "checks": [], "warnings": []}

    def check(label, condition):
        if not bool(condition):
            raise ValueError(f"Data validation failed: {label}")
        report["checks"].append(label)

    grains = {
        "data/volume_nr.csv": KEY, "data/media_investment.csv": MEDIA_KEY,
        "data/media_warmup.csv": MEDIA_KEY, "data/holidays.csv": ["week"],
        "data/macro.csv": ["week", "country"], "data/weather.csv": ["week", "region"],
        "metadata/vehicle_lookup.csv": ["vehicle_id"]}
    for name, required in REQUIRED.items():
        df = frames[name]
        check(f"{name}: required columns", set(required).issubset(df.columns))
        check(f"{name}: required values present", not df[required].isna().any().any())
        check(f"{name}: unique source grain", not df.duplicated(grains[name]).any())
        values = df[required].select_dtypes(include="number").to_numpy()
        check(f"{name}: finite numeric values", np.isfinite(values).all())
        if "week" in df:
            dates = pd.to_datetime(df.week, format="%Y-%m-%d", errors="raise")
            check(f"{name}: Saturday week endings", dates.dt.dayofweek.eq(5).all())
    outcome = frames["data/volume_nr.csv"]
    lookup = frames["metadata/vehicle_lookup.csv"]
    check("positive volume and company net realization",
          (outcome.volume_kg > 0).all() and (outcome.net_realization_inr_per_kg > 0).all())
    check("positive comparable price index", (outcome.price_index_comp > 0).all())
    check("distribution fractions ordered in [0, 1]",
          ((outcome.numeric_distribution >= 0) & (outcome.weighted_distribution <= 1) &
           (outcome.weighted_distribution >= outcome.numeric_distribution)).all())
    weeks = sorted(outcome.week.unique())
    check("outcome weeks are continuous", list(pd.date_range(weeks[0], weeks[-1], freq="W-SAT").strftime("%Y-%m-%d")) == weeks)
    panel = pd.MultiIndex.from_product([weeks, sorted(outcome.brand.unique()), sorted(outcome.region.unique())], names=KEY)
    check("complete weekly brand-region outcome panel", set(outcome.set_index(KEY).index) == set(panel))
    for name in ["data/media_investment.csv", "data/media_warmup.csv"]:
        media = frames[name]
        check(f"{name}: nonnegative spend", (media.inr_spend >= 0).all())
        mapped = media.merge(lookup[["vehicle_id", "media_channel"]], on="vehicle_id", how="left", validate="many_to_one", suffixes=("", "_expected"))
        check(f"{name}: known vehicle-channel mapping", mapped.media_channel.eq(mapped.media_channel_expected).all())
        expected = pd.MultiIndex.from_product([sorted(media.week.unique()), sorted(outcome.brand.unique()),
                                              sorted(outcome.region.unique()), sorted(lookup.vehicle_id)], names=MEDIA_KEY)
        check(f"{name}: complete media panel including explicit zeroes", set(media.set_index(MEDIA_KEY).index) == set(expected))
    history = frames["data/media_investment.csv"]
    warmup = frames["data/media_warmup.csv"]
    check("historical media and outcome cover identical weeks", set(history.week) == set(weeks))
    warm_weeks = sorted(warmup.week.unique())
    check("warmup precedes outcomes", max(warm_weeks) < min(weeks))
    full_weeks = warm_weeks + weeks
    check("warmup and history form continuous weeks", list(pd.date_range(full_weeks[0], full_weeks[-1], freq="W-SAT").strftime("%Y-%m-%d")) == full_weeks)
    check("binary holiday indicators", frames["data/holidays.csv"][HOLIDAYS].isin([0, 1]).all().all())
    check("single national macro series", frames["data/macro.csv"].country.nunique() == 1)
    check("nonnegative rainfall", (frames["data/weather.csv"].rainfall_mm >= 0).all())
    report["warnings"] = [
        "Synthetic v2 sales use a different generating equation; exact truth-parameter recovery is not an acceptance criterion.",
        "Synthetic weekly spends inherit constant daily rates within each source month; within-month independent campaign variation is limited.",
        "National buying allocations are measurement inputs, not independent regional purchasing options."
    ]
    report.update(passed=True, outcome_rows=len(outcome), media_rows=len(history), weeks=len(weeks), warmup_weeks=len(warm_weeks))
    return report


def prepare(path: str | Path, config: dict, output_dir: str | Path) -> tuple[dict, dict]:
    frames, provenance = read_sources(path)
    validation = validate_sources(frames)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "validation.json").write_text(json.dumps(validation, indent=2))
    df = frames["data/volume_nr.csv"].copy()
    df = df.merge(frames["data/holidays.csv"], on="week", how="left", validate="many_to_one")
    macro_cols = ["week", "consumer_income_index", "inflation", "unemployment_rate"]
    df = df.merge(frames["data/macro.csv"][macro_cols], on="week", how="left", validate="many_to_one")
    df = df.merge(frames["data/weather.csv"][["week", "region", "temperature_c", "rainfall_mm"]],
                  on=["week", "region"], how="left", validate="many_to_one")
    features = config["features"]
    if set(features) - set(df):
        raise ValueError(f"Unknown non-media features: {set(features) - set(df)}")
    forbidden = {"volume_kg", "net_revenue_inr", "net_realization_inr_per_kg", "is_synthetic"}
    if set(features) & forbidden or any("spend" in f or "exposure" in f or "impression" in f for f in features):
        raise ValueError("Features must be observed non-media controls, not target-derived or media columns.")
    weeks, brands, regions = [sorted(df[c].unique().tolist()) for c in ["week", "brand", "region"]]
    lookup = frames["metadata/vehicle_lookup.csv"].sort_values("vehicle_id")
    vehicles = lookup.vehicle_id.tolist()
    channels = sorted(lookup.media_channel.unique())
    channel_index = [channels.index(c) for c in lookup.media_channel]
    index = pd.MultiIndex.from_product([weeks, brands, regions], names=KEY)
    df = df.set_index(KEY).reindex(index)
    if df[["volume_kg"] + features].isna().any().any():
        raise ValueError("Missing joined observations. Investigate sources; imputation is not automatic.")
    n_train = len(weeks) - int(config["validation_weeks"]) - int(config["test_weeks"])
    if n_train < 104 or min(config["validation_weeks"], config["test_weeks"]) < 1:
        raise ValueError("Require at least 104 training weeks and nonempty validation/test periods.")
    shape = (len(weeks), len(brands), len(regions))
    raw_x = df[features].to_numpy(dtype=float).reshape(*shape, len(features))
    centers, scales = np.zeros((len(brands), len(features))), np.ones((len(brands), len(features)))
    constant_features = []
    for b, brand in enumerate(brands):
        for f, feature in enumerate(features):
            values = raw_x[:n_train, b, :, f]
            if feature not in HOLIDAYS:
                centers[b, f] = values.mean()
                sd = values.std()
                scales[b, f] = sd if sd > 1e-10 else 1.0
            if values.std() < 1e-10:
                constant_features.append({"brand": brand, "feature": feature})
    x = (raw_x - centers[None, :, None, :]) / scales[None, :, None, :]
    warm_weeks = sorted(frames["data/media_warmup.csv"].week.unique())
    full_weeks = warm_weeks + weeks
    full_index = pd.MultiIndex.from_product([full_weeks, brands, regions, vehicles], names=MEDIA_KEY)
    media = pd.concat([frames["data/media_warmup.csv"], frames["data/media_investment.csv"]], ignore_index=True)
    spend = media.set_index(MEDIA_KEY).inr_spend.reindex(full_index)
    if spend.isna().any():
        raise ValueError("Missing spend rows; zero must be explicit, not inferred from missing records.")
    spend = spend.to_numpy().reshape(len(full_weeks), len(brands), len(regions), len(vehicles)) / config["spend_unit_inr"]
    dates = pd.DatetimeIndex(weeks)
    time = ((dates - dates[0]).days.to_numpy() / 365.25)
    angle = 2 * np.pi * time
    fourier = np.column_stack([fn(k * angle) for k in range(1, int(config["fourier_order"]) + 1) for fn in [np.sin, np.cos]])
    data = {"y": df.volume_kg.to_numpy().reshape(shape) / config["volume_unit_kg"], "x": x,
            "spend": spend, "time": time, "fourier": fourier,
            "centers": centers, "scales": scales,
            "net_price": df.net_realization_inr_per_kg.to_numpy().reshape(shape)}
    splits = ["train"] * n_train + ["validation"] * config["validation_weeks"] + ["test"] * config["test_weeks"]
    metadata = {"config": config, "provenance": provenance, "weeks": weeks, "warmup_weeks": warm_weeks,
                "brands": brands, "regions": regions, "vehicles": vehicles,
                "vehicle_labels": lookup.vehicle.tolist(), "channels": channels,
                "channel_index": channel_index, "features": features, "n_train": n_train,
                "n_warmup": len(warm_weeks), "splits": splits, "constant_training_features": constant_features,
                "processing": "Training-only centering/scaling of continuous controls by brand; binary flags unchanged; fixed INR-to-lakh and kg-to-tonne conversions. No imputation or ground-truth inputs."}
    df["split"] = np.repeat(splits, len(brands) * len(regions))
    df.reset_index().to_csv(out / "joined_observations.csv", index=False)
    pd.DataFrame([{"brand": brand, "feature": f, "reference": centers[b, j], "scale": scales[b, j],
                   "binary_unchanged": f in HOLIDAYS}
                  for b, brand in enumerate(brands) for j, f in enumerate(features)]).to_csv(out / "preprocessing.csv", index=False)
    np.savez_compressed(out / "prepared.npz", **data)
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2))
    return data, metadata


def load_prepared(path: str | Path) -> tuple[dict, dict]:
    path = Path(path)
    with np.load(path / "prepared.npz", allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files}
    return data, json.loads((path / "metadata.json").read_text())
