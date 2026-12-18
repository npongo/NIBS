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


def build_datasets() -> pd.DataFrame:
    docs = doc_rows()
    rows = []
    for name, url in sorted(nib_urls.items(), key=lambda kv: kv[0].lower()):
        p = parse(name)
        sheet, desc, notes, deps = docs.get(name.lower(), ("", "", "", ""))
        has_geom = p["prefix"] == "vwM" or "boundaries" in name.lower()
        gwp = "yes" if (p["prefix"] in ("vwA", "vwG", "vwM") and
                        ("co2e" in name.lower() or "n_balance" in name.lower() or "residue" in name.lower())) else "no"
        rows.append(dict(dataset=name, **p, summary=summary(p), description=desc, notes=notes, depends_on=deps,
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
