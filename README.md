# Potential for reducing greenhouse gas emissions from cropland in India: where, Which(crop), and Who(farmers)

This repository stores the code used to generate the graphs for the **[paper](https://iopscience.iop.org/article/10.1088/1748-9326/ae499c)**, along with example notebooks showing how to access and use the data and documentation.

The data are district-level estimates of cropland greenhouse gas (GHG) emissions in India: methane (CH$_4$) from rice, nitrous oxide (N$_2$O) from fertilizer and nutrient management, nitrogen balance, and crop residue burning. Each gas is estimated with several published models, so you can see how much the answer depends on the model.

The full database (~178 GiB, DuckDB) is hosted on Dropbox and can be downloaded **[here](https://www.dropbox.com/scl/fi/smggq1ewhi07h0jzu5spq/india_agriculture_census_ghg_results_v2.duckdb?rlkey=ipch2mku8rtb0x1vo08xqdr9y&st=lawcyar0&dl=1)**. **You don't need it to get started.** Every table and view is also exported as a separate parquet file that can be read directly from the web. The links are in the **[database documentation spreadsheet](Documentation/database%20documentation.xlsx)** and in [`Shared/NIBSUrls.py`](Shared/NIBSUrls.py).

## Ways to get started

| I want to... | Go to |
|---|---|
| Ask questions in plain English | [Ask the data with AI](#ask-the-data-with-ai) |
| Run a few basic queries in Python | [Getting Started notebook](Examples/getting_started.ipynb) |
| See a full analysis | [Rice/wheat example notebook](Examples/reducing_rice_wheat_GHG.ipynb) |
| Reproduce the paper's graphs | [Paper folder](Paper/) |
| Understand the methods and database | [Documentation folder](Documentation/) |
| Find the right dataset (for people and AI assistants) | [Data dictionary](Documentation/data_dictionary.csv) and [llms.txt](llms.txt) |

## Ask the data with AI
The **[Skills folder](./Skills/)** makes the data "chattable". Install a skill, then ask questions in plain English. The assistant finds the right parquet files, queries them with DuckDB and explains the result.

| Assistant | How to install |
|---|---|
| **Claude** | Add the **[Claude skill](./Skills/claude_india-crop-ghg.skill)** to Claude (upload it as a skill in your Claude settings). |
| **ChatGPT** | Unzip **[india-crop-ghg-chatgpt.zip](./Skills/india-crop-ghg-chatgpt.zip)** and follow `setup_guide.md`. |
| **Microsoft Copilot Cowork** | Use **[india-crop-ghg-cowork.zip](./Skills/india-crop-ghg-cowork.zip)**. |
| **GitHub Copilot** | Built in: the repository includes a Copilot skill in [`.github/skills`](.github/skills/india-crop-ghg/). Open the repo in Copilot and ask. |

> **Requirements: the assistant must be able to download the data.** The data is not stored in this repository. It is read from public parquet files hosted on Dropbox, using DuckDB and Python. The assistant therefore needs:
> - **Internet access to Dropbox** (`www.dropbox.com`, plus the `*.dl.dropboxusercontent.com` hosts Dropbox redirects downloads to) and to **`extensions.duckdb.org`**, which DuckDB uses to fetch its `httpfs` extension.
> - **Python 3 with `duckdb`, `pandas`, `pyarrow` and `requests`** (plus `matplotlib` for charts, and `geopandas` and `plotnine` for maps).
> - **Room to cache files locally.** Individual parquet files are modest, but district map views include geometry and can be large.
>
> Restricted sandboxes, such as some cloud, enterprise or Cowork environments, often block these hosts, and queries then fail with connection or 403 errors. If that happens, run the assistant somewhere with open network access, such as Claude Code on your own computer, or download the parquet files yourself and give the assistant their local paths.

> **Use with care.** This is experimental. AI assistants can pick the wrong dataset, filter incorrectly or misread a column. Ask the assistant to say **which dataset, model and GWP horizon** it used, and check important numbers against the [documentation](Documentation/).

### Example prompts
These are the same four questions answered in the [Getting Started notebook](Examples/getting_started.ipynb), so you can compare the AI answer with the notebook output.

1. **National totals and model disagreement**
   > *How much greenhouse gas does Indian cropland emit each year, split by rice methane, N₂O and residue burning? Use the 100-year GWP, and show how much the different models disagree.*

2. **Rice methane hotspots**
   > *Which 10 districts have the highest total methane emissions from rice, and which 10 have the highest emissions per hectare? Use the Bhatia 2013 model and the 100-year GWP, and tell me which dataset you used.*

3. **Residue burning hotspots**
   > *Which 10 districts have the highest greenhouse gas emissions from crop residue burning? Show total emissions and emissions per hectare, and chart the top 10.*

4. **Nitrogen over-application**
   > *In which districts is the nitrogen balance per hectare highest, meaning the most nitrogen is applied beyond what crops take up? List the top 10 and explain what the numbers mean.*

Once those work, try the questions the paper is about, **where** (district), **which crop** and **who** (farm size):

> *Which farm-size class contributes the most rice methane nationally, and does it change between models?*

> *Compare the N₂O estimates for rice across all available models. Which districts have the highest estimates under every model?*

> *Find districts with both high nitrogen balance and low rice yield, as candidates for fertilizer-efficiency projects.*

## Getting Started notebook
**[Examples/getting_started.ipynb](Examples/getting_started.ipynb)** is the quickest way to try the data in Python. It reads the parquet files directly from the web, so there is nothing to download, and answers the four questions above in a few short cells. To run it:

```bash
git clone https://github.com/npongo/NIBS.git
cd NIBS
uv sync            # or: pip install duckdb pandas matplotlib pyarrow jupyter
jupyter lab Examples/getting_started.ipynb
```

The [rice/wheat notebook](Examples/reducing_rice_wheat_GHG.ipynb) is a longer example that identifies districts where improving nitrogen use could raise yields and cut N$_2$O emissions.

## Repository contents
- **[Examples](Examples/)**: Jupyter notebooks that show how to use the data, starting with the Getting Started notebook.
- **[Skills](Skills/)**: AI skills for Claude, ChatGPT and Copilot Cowork (see above).
- **[Paper](Paper/)**: the code used to generate the graphs in the published paper.
- **[Documentation](Documentation/)**: the database documentation, a detailed description of the methods, and [`data_dictionary.csv`](Documentation/data_dictionary.csv), a one-row-per-dataset catalogue (regenerate it with `python Shared/build_data_dictionary.py`; add `--columns` to also list every dataset's columns).
- **[llms.txt](llms.txt)**: a plain-text guide that tells AI assistants where the data is, how to read it and the rules for answering correctly.
- **[Shared](Shared/)**: helper code, including `NIBSUrls.py` (dataset name to URL) and `NIBSData2.py` (local caching, queries and map helpers).

### Naming convention of data files
The naming convention of the data files is as follows:
<view prefix><admin level><GHG gas><aggregation variable><crop><name><model>
|**Part**|**Description**|
|-------------------------------|----------|
|**view prefix**|
|vwA_ | Analytical view, packages raw table data in an analysis-ready manner. Prefer these views to raw table data.|
|vwM_ | Map view. These data tables can be used to draw maps of the associated variables. They are typically aggregated but may require filtering by GWP, model or other variables before there is one record per mapping unit. They will have a admin level that is either district or national that indicates what the spatial mapping unit is. |
|vwG_ | Graph view. These datasets support the creation of graphs other than maps. They contain tabular data. |
|vwR_ | Report view. These dataset have prepackaged information for a report. |
|**admin level**|
|district | District level. The data represents a district estimate. |
|national | National level. The data is aggregated at national level |
|**GHG gas**|
|n2o| Nitrous oxide from nutrient management and the additions of synthetic and organic fertilizer. |
|ch4| Methane from rice production | 
|Residue | $N_2O$ and $CH_4$ from the burning of crop residues.|
|n2o_n | Converted to $N_2O-N$ as the unit.
|n2o_co2e | $N_2O$ converted to $CO_2e$ based on AR6 GWP values. The gwp_time_period should be filtered to either 100 or 20. |
|ch4_co2e | $CH_4$ converted to $CO_2e$ GWP base on AR6 GWP values. The gwp_time_period should be filtered to either 100 or 20. |
|**aggregation variable**|
|farm_size | Data aggregated across the farm size categorical variable. |
|irrigated | Data aggregated across the irrigation status categorical variable, irrigated or rainfed. |
|apy_crop| Data aggregated across the crops reported in the APY dataset.|
|**crop**|
|rice| Data is for rice only.|
|upland_crop | Data is for crops other than rice. |
|**name**| Descriptive name.|
|**model**|
|bhatia_2013| Data estimated using the Bhatia et al. 2013 EF models for $N_2O$ and $CH_4$.
|IPCC_2019| Data estimated using the EF IPCC updated methodology in 2019 models for $N_2O$ and $CH_4$.
|Eagle_2020| Data estimated using the model from Eagle et al. 2020 for $N_2O$.
|Shcherbak_2014| Data estimated using the non-linear model from Shcherbak et al. 2014|
|hiroko_akiyama_2005| Data estimated using the water regime EF model from Akiyama et al. 2005|
|karan_2021| Residue burn emission estimated using the RPR functions from Karan et al. 2021. If a residue burning dataset does not end in Karen_2021 then the RPR data is from the Biomass Atlas v2.0 the suffix 28 means the data represents the Biomass Atlas v2.0 results limited to the coresponding 28 crops in the Karen et al 2021 data results.|
|all_models| Contains results from all models and may need filtering by the model variable.|

**NOTE:** All analysis should be done with datasets starting with "vw[A,G,M]". Most datasets will need filtering and/or aggregating to achieve the final result.
	
## Accessing the raw data
The parquet files are publicly available at the URLs in the **[database documentation spreadsheet](Documentation/database%20documentation.xlsx)** (also in [`Shared/NIBSUrls.py`](Shared/NIBSUrls.py)). They can be opened in Excel using the method described **[here](https://medium.com/@simon.peter.mueller/excel-parquet-integration-mastering-data-analysis-with-duckdb-6a6a6b773128)**. The examples below use DuckDB from Python or R.

### Python: query a parquet file directly from its URL
```python
import sys
sys.path.append("<path to this repository>")
import duckdb
from Shared.NIBSUrls import nib_urls

url = nib_urls["vwM_district_residue_burning_co2e"]
df = duckdb.sql(f"""
    SELECT * EXCLUDE geog
    FROM read_parquet('{url}')
    WHERE gwp_time_period = 100
""").df()
df.head()
```

### Python: load a spatial parquet file as a GeoDataFrame
```python
import duckdb
import geopandas as gpd

table_path = "<local path or URL of a vwM_ parquet file>"
with duckdb.connect(database=":memory:") as con:
    con.execute("install spatial")
    con.execute("load spatial")
    df = con.execute(f"""
        SELECT * EXCLUDE geog, CAST(geog AS string) AS geog
        FROM read_parquet('{table_path}')
    """).fetch_df()

gdf = gpd.GeoDataFrame(df, geometry=gpd.GeoSeries.from_wkt(df["geog"]), crs="EPSG:4326")
gdf.head()
```

### Python: use the helper class for local caching
```python
# clone the repository first
from os import path
from Shared import NIBSData2

nibs = NIBSData2.NIBSData(data_dir="./Data", chart_dir="./Graphs")  # folders are created if missing; parquet files are cached in data_dir after first use
sql = f"""select *
from read_parquet('{path.join(nibs.data_dir, 'vwG_national_ch4_summary_all_models.parquet')}')"""
df = nibs.query_dataset(sql)  # takes SQL, so you can add where clauses. Use nibs.load_dataset to load a dataset by name only.
df.head()
```

### R: load a table
```r
library(duckdb)

con <- dbConnect(duckdb::duckdb(), dbdir = ":memory:")
result <- dbGetQuery(con, "SELECT * FROM read_parquet('<URL or path to parquet file>')")
print(head(result))
```

## Website License
<a rel="license" href="http://creativecommons.org/licenses/by-sa/4.0/"><img alt="Creative Commons License" style="border-width:0" src="https://i.creativecommons.org/l/by-sa/4.0/88x31.png" /></a><br />This work is licensed under a <a rel="license" href="http://creativecommons.org/licenses/by-sa/4.0/">Creative Commons Attribution-ShareAlike 4.0 International License</a>.
