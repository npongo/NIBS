"""Build the NIBS machine-readable data dictionary.

Writes (into ../Documentation by default):
  data_dictionary.csv          one row per dataset: parsed name parts, description, depends-on, URL.
                               Built offline from `database documentation.xlsx` + `Shared/NIBSUrls.py`.
  data_dictionary_columns.csv  one row per dataset column (name, type). Only written with --columns,
                               because it reads the schema of every parquet file over the web
                               (needs internet access to Dropbox and DuckDB's httpfs extension).

Usage (from the repo root):
    pip install duckdb pandas openpyxl
    python Shared/build_data_dictionary.py             # dataset-level dictionary, no network needed
    python Shared/build_data_dictionary.py --columns   # also dump every dataset's columns
"""
import argparse
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from Shared.NIBSUrls import nib_urls  # noqa: E402

XLSX = ROOT / "Documentation" / "database documentation.xlsx"

PREFIXES = {"vwA": "analytical view", "vwG": "graph view (tabular)", "vwM": "map view (has geog column)",
            "vwR": "report view"}
ADMIN = ["district", "national", "state"]
# longest first so n2o_co2e wins over n2o
GASES = [("n2o_co2e", "N2O as CO2e"), ("ch4_co2e", "CH4 as CO2e"), ("n2o_n", "N2O as N2O-N"),
         ("residue_burning", "crop residue burning (CH4 + N2O)"), ("n_balance", "nitrogen balance"),
         ("n2o", "N2O"), ("ch4", "CH4")]
AGG = [("farm_size", "farm size class"), ("farmsize", "farm size class"), ("irrigated", "irrigation status"),
       ("apy_crop", "APY crop"), ("crop", "crop")]
CROPS = [("upland_crop", "upland (non-rice) crops"), ("rice", "rice")]
MODELS = {"bhatia_2013": "Bhatia et al. 2013", "ipcc_2019": "IPCC 2019 refinement", "eagle_2020": "Eagle et al. 2020",
          "shcherbak_2014": "Shcherbak et al. 2014", "shcherback_2014": "Shcherbak et al. 2014",
          "hiroko_akiyama_2005": "Akiyama et al. 2005", "karan_2021": "Karan et al. 2021",
          "nikolaisen_2023": "Nikolaisen et al. 2023", "yan_2005": "Yan et al. 2005", "all_models": "all models"}


def doc_rows() -> dict:
    """name -> (sheet, description, notes, depends_on) from the documentation workbook."""
    out = {}
    for sheet in ("Tables", "Views"):
        df = pd.read_excel(XLSX, sheet_name=sheet, header=None)
        hdr = df.index[df[0].astype(str).str.strip().str.lower() == "name"][0]
        for _, r in df.iloc[hdr + 1:].iterrows():
            name = str(r[0]).strip()
            if name and name != "nan":
                get = lambda i: "" if pd.isna(r[i]) else str(r[i]).strip()
                if sheet == "Tables":
                    out[name.lower()] = (sheet, get(1), get(2), "")
                else:
                    out[name.lower()] = (sheet, get(1), "", get(2))
    return out


def parse(name: str) -> dict:
    n = name.lower()
    prefix = ("vw" + n[2].upper()) if n.startswith("vw") else ""
    kind = PREFIXES.get(prefix, "") if prefix else "base table"
    rest = n[len(prefix) + 1:] if prefix else n
    admin = next((a for a in ADMIN if re.match(rf"{a}(_|$)", rest)), "")
    gas = next((g for g, _ in GASES if re.search(rf"(^|_){g}(_|$)", rest)), "")
    if not gas and re.search(r"(^|_)n_bal(_|$)", rest):
        gas = "n_balance"
    agg = next((a for a, _ in AGG if re.search(rf"(^|_){a}(_|$)", rest)), "")
    crop = next((c for c, _ in CROPS if re.search(rf"(^|_){c}(_|$)", rest)), "")
    model = next((m for m in MODELS if rest.endswith(m) or f"_{m}_" in rest), "")
    model = "shcherbak_2014" if model == "shcherback_2014" else model
    return dict(prefix=prefix or "", kind=kind, admin_level=admin, gas=gas, aggregation=agg.replace("farmsize", "farm_size"),
                crop=crop, model=model)


def summary(p: dict) -> str:
    bits = [p["kind"]] if p["kind"] else []
    if p["admin_level"]:
        bits.append(f"{p['admin_level']}-level")
    gas = dict(GASES).get(p["gas"], "")
    if gas:
        bits.append(gas)
    if p["crop"]:
        bits.append(f"for {dict(CROPS)[p['crop']]}")
    if p["aggregation"]:
        bits.append(f"by {dict(AGG)[p['aggregation']]}")
    if p["model"]:
        bits.append(f"using {MODELS[p['model']]}")
    return " ".join(bits)



# Hand-written descriptions for datasets whose names do not follow the naming grammar.
# These were inferred from the dataset name and how the repo's code uses it; verify before relying on them.
CURATED = {
    "ch4_bhatia_kg_ch4_ha_season_summmary": "Summary (Monte Carlo) of seasonal kg CH4 per ha for the Bhatia et al. 2013 methane model. The name has three m's.",
    "crop_proportion_by_farm_size": "Proportion of cropped area by crop within each farm size class (see Graphs/CropAreaProportionByLandhold.png).",
    "green_manure_t_ha": "Tonnes per hectare of green manure applied; an input to the organic-fertilizer rates used in the methane models.",
    "n2o_product_nitrogen_content_database": "Nitrogen content of crop products (grain/yield), used to estimate nitrogen removed in the N-balance model.",
    "n2o_shcherbak_2014_summary": "Summary of the Monte Carlo results of the Shcherbak et al. 2014 non-linear N2O model; feeds the vwA_n2o_*_shcherbak_2014 views.",
    "supkota_2019_co2e_kg_ha": "Emission values in kg CO2e per ha from a 2019 source (supkota_2019). Purpose not documented; likely a comparison dataset.",
    "vwG_National_co2e_summmary_all_gases_all_models": "National CO2e emissions for every gas (rice CH4, N2O from rice and upland crops, residue burning) from every model, in wide format. Filter gwp_time_period.",
    "vwG_National_co2e_summmary_all_gases_all_models_long": "Long-format version of the national all-gases, all-models CO2e summary: one row per gas, model and statistic with value, sd and units. Used for the paper's national comparison figure. Filter gwp_time_period.",
    "vwG_National_total_co2e_emissions_all_models_combinations": "National total CO2e emissions for combinations of the models across gases (one model per gas), showing the range of possible national totals.",
    "vwA_fym_mineralization_areas": "Areas over which farmyard manure (FYM) and manure nitrogen is mineralised in each subsequent year; used to estimate total nitrogen inputs.",
    "tehsil_boundaries": "Tehsil (sub-district) administrative boundaries, with geometry.",
    "imported_tables": "Internal database bookkeeping table. Purpose not documented.",
    "missing_ids": "Internal database utility table listing missing ids. Purpose not documented.",
    "qwp": "Internal utility table. Purpose not documented; the name may be a misspelling of gwp (global warming potentials).",
    "shareable_links": "Internal table of the shareable download links for the exported parquet files.",
    "table_record_count": "Internal table of record counts per database table.",
    "vwR_total_fertilizer_nutrients_by_farm_size_crop_irrigation": "Report view: total fertilizer nutrients applied, by farm size, crop and irrigation status.",
}


def _measure(p: dict, n: str) -> str:
    gas = p["gas"]
    if gas == "ch4_co2e":
        return "rice methane (CH4) emissions expressed as CO2e (AR6 GWP)"
    if gas == "ch4":
        return "rice methane (CH4) emissions"
    if gas == "n2o_co2e":
        return "N2O emissions from nutrient management expressed as CO2e (AR6 GWP)"
    if gas == "n2o_n":
        return "N2O emissions expressed as N2O-N"
    if gas == "n2o":
        return "N2O emissions from nutrient management"
    if gas == "residue_burning":
        return "crop residue burning emissions (CH4 + N2O as CO2e)" if "co2e" in n else "crop residue burning emissions"
    if gas == "n_balance":
        return "nitrogen balance (N applied minus N removed)"
    return ""


def describe(name: str, p: dict) -> str:
    """Compose a description from the parsed name. Inferred, so it says so (via description_source)."""
    if name in CURATED:
        return CURATED[name]
    n = name.lower()
    m = _measure(p, n)
    if not m:
        if "fert_by_farm_size" in n:
            crop = "rice" if "_rice_" in n else "upland (non-rice) crops" if "upland" in n else "all crops"
            return f"Inorganic and organic fertilizer application by farm size class for {crop}."
        if "farmsize_area_proportion" in n:
            return "Proportion of cropped area in each farm size class, by district."
        return ""
    crop = dict(CROPS).get(p["crop"], "")
    crop_txt = f" for {crop}" if crop and not (crop == "rice" and p["gas"] in ("ch4", "ch4_co2e")) else ""
    model = MODELS.get(p["model"], "")
    model_txt = (" Includes all models." if p["model"] == "all_models" else f" Model: {model}.") if model else ""
    if "28" in n.split("_") or "44" in n.split("_"):
        crops_n = "28" if "28" in n.split("_") else "44"
        crop_txt += f" ({crops_n}-crop set)"
    level = {"district": "district", "national": "national"}.get(p["admin_level"], "")
    if "corr_wide" in n:
        what = f"Wide-format Spearman rank correlations between the models' district estimates of {m}{crop_txt}."
        return what
    if "spearman_correlation" in n:
        return f"District-level Spearman correlations between model rankings of {m} by farm size.{model_txt}"
    if "_rank_" in n or n.split("_")[2:3] == ["rank"]:
        if "yield" in n:
            return f"District ranks of {m} per unit of crop yield, by model."
        return f"District ranks of {m} by farm size class, by model.{model_txt}"
    if "_max_" in n or n.split("_")[2:3] == ["max"]:
        by = "farm size class" if "farm_size" in n else "APY crop" if "apy_crop" in n else "category"
        per = " per unit of crop yield" if "yield" in n else ""
        six = " Crops are grouped into the most frequently maximal crops plus 'Other Crops' (6 classes)." if "6_class" in n else ""
        return f"For each district, the {by} with the highest {m}{per}.{six}{model_txt}"
    agg = dict(AGG).get(p["aggregation"], "")
    by = f", by {agg}" if agg else ""
    if p["prefix"] == "vwG" and "_summary" in n:
        return f"{level.capitalize()} summary statistics (e.g. mean, sd, range) of {m}{crop_txt}{by}.{model_txt}"
    if "_results" in n:
        if p["prefix"] == "vwM":
            return f"District-level results for {m}{crop_txt}{by}.{model_txt}"
        return (f"Results at the unit-of-analysis level (district x crop x farm size x irrigation status) "
                f"for {m}{crop_txt}{by}.{model_txt}")
    if "_summary" in n:
        return f"{level.capitalize()} summary of {m}{crop_txt}{by}.{model_txt}"
    if p["prefix"] in ("vwM", "vwG", "vwA"):
        txt = f"{level.capitalize() + ' ' if level else ''}{m}{crop_txt}{by}.{model_txt}".strip()
        return txt[0].upper() + txt[1:]
    return ""


def build_datasets() -> pd.DataFrame:
    docs = doc_rows()
    rows = []
    for name, url in sorted(nib_urls.items(), key=lambda kv: kv[0].lower()):
        p = parse(name)
        sheet, desc, notes, deps = docs.get(name.lower(), ("", "", "", ""))
        src = "documentation workbook" if desc else ""
        if not desc:
            desc = describe(name, p)
            src = ("inferred from the dataset name" if name not in CURATED else "inferred (curated)") if desc else ""
        has_geom = p["prefix"] == "vwM" or "boundaries" in name.lower()
        gwp = "yes" if (p["prefix"] in ("vwA", "vwG", "vwM") and
                        ("co2e" in name.lower() or "n_balance" in name.lower() or "residue" in name.lower())) else "no"
        rows.append(dict(dataset=name, **p, summary=summary(p), description=desc, description_source=src, notes=notes, depends_on=deps,
                         has_geometry=has_geom, check_gwp_time_period_filter=gwp,
                         recommended=p["prefix"] in ("vwA", "vwG", "vwM"), documented=bool(sheet),
                         parquet_url=url))
    return pd.DataFrame(rows)


def build_columns(datasets: pd.DataFrame) -> pd.DataFrame:
    import duckdb
    out = []
    for name, url in zip(datasets["dataset"], datasets["parquet_url"]):
        try:
            d = duckdb.sql(f"DESCRIBE SELECT * FROM read_parquet('{url}')").df()
            out += [dict(dataset=name, column=r["column_name"], type=r["column_type"]) for _, r in d.iterrows()]
            print("ok  ", name)
        except Exception as e:  # keep going; report at the end
            print("FAIL", name, str(e)[:100])
    return pd.DataFrame(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--columns", action="store_true", help="also dump each dataset's columns (needs internet)")
    ap.add_argument("--out", default=str(ROOT / "Documentation"))
    a = ap.parse_args()
    out = Path(a.out)
    ds = build_datasets()
    ds.to_csv(out / "data_dictionary.csv", index=False)
    print(f"wrote {len(ds)} datasets -> {out / 'data_dictionary.csv'}")
    if a.columns:
        cols = build_columns(ds)
        cols.to_csv(out / "data_dictionary_columns.csv", index=False)
        print(f"wrote {len(cols)} columns -> {out / 'data_dictionary_columns.csv'}")
