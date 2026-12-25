# Olist E-commerce Logistics Analysis

An interactive dashboard and set of analysis notebooks for exploring shipping costs, delivery performance, and logistics optimization in the Brazilian E-Commerce Public Dataset by Olist.

The Streamlit app is titled **Olist Logistics Dashboard**. It focuses on historical analytics; the prediction models explored in the notebooks are not currently connected to the dashboard.

## Dashboard

Run the app locally to explore:

- **Overview** — order and freight KPIs, monthly trends, and delivery health.
- **Cost intelligence** — category freight rankings, shipping burden, and product-weight comparisons.
- **Geography** — state-level freight, delivery delays, and interstate shipping.
- **Delivery performance** — on-time rates, delivery-time distributions, and review-score comparisons.
- **Cost simulator** — estimate potential freight savings under different targeting and reduction assumptions.

The sidebar filters by purchase year, customer state, and order status. Cost, geography, and delivery reports can be exported as CSV.

## Data

Download the [Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) and place the CSV files in a `dataset/` directory at the project root.

The dashboard requires:

- `olist_orders_dataset.csv`
- `olist_order_items_dataset.csv`
- `olist_products_dataset.csv`
- `olist_customers_dataset.csv`

These files enrich the dashboard when present:

- `product_category_name_translation.csv` — translates category names into English.
- `olist_sellers_dataset.csv` — enables seller-state and interstate analysis.
- `olist_order_reviews_dataset.csv` — enables review-score analysis.

The geolocation dataset and the generated files in `graphs/` are not read by the dashboard.

> **Git note:** `dataset/` is excluded by `.gitignore`. For a Git-based deployment, make sure the required CSVs are available to the deployed app. Only add raw data to a repository if you are comfortable publishing it there; public repositories make committed files publicly downloadable.

## Run locally

Python 3.10 or newer is recommended.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

On macOS or Linux, activate the virtual environment with:

```bash
source .venv/bin/activate
```

The app expects its input files under `dataset/`. It reports a clear error if a required CSV is missing.

## Project structure

```text
app.py                 Streamlit dashboard
requirements.txt       Dashboard dependencies
.streamlit/config.toml Dashboard theme
dataset/               Olist source CSV files (not tracked by default)
notebooks/             Analysis and modeling notebooks
graphs/                Generated charts and summary CSVs
```

The notebooks cover dataset understanding, delivery and geographic analysis, delay and delivery-time prediction, and logistics cost optimization. Their model outputs are separate from the dashboard.

## Deploy to Render

1. Push `app.py`, `requirements.txt`, `.streamlit/config.toml`, and the required data CSVs to a GitHub branch.
2. In Render, create a **Web Service** and connect the repository and branch containing those files.
3. Set the build command to:

   ```text
   pip install -r requirements.txt
   ```

4. Set the start command to:

   ```text
   streamlit run app.py --server.address 0.0.0.0 --server.port $PORT
   ```

5. Leave the root directory blank, deploy, and open the URL Render provides.

Because `dataset/` is ignored by Git, the data files must be deliberately made available in the deployment environment. The geolocation CSV is not required by this app.