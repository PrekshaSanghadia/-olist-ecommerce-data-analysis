# Olist Brazilian E-Commerce Logistics Analysis

An interactive dashboard and analysis notebooks for understanding shipping costs, delivery performance, and logistics optimization using the Brazilian E-Commerce Public Dataset by Olist.

**Live dashboard:** [Open Olist Logistics Dashboard](https://olist-ecommerce-data-analysis.onrender.com)

## Project goals

This project explores questions such as:

- Which product categories and customer states contribute most to freight spend?
- How does shipping burden compare with product value?
- Where do delivery delays occur, and how do they relate to customer reviews?
- What savings might result from targeted freight-reduction scenarios?

## Dashboard

The Streamlit dashboard includes five views:

| View | What it shows |
| --- | --- |
| Overview | Order and freight KPIs, monthly trends, and delivery health |
| Cost intelligence | Category freight rankings, shipping burden, and product-weight comparisons |
| Geography | State-level freight, delays, and interstate shipping |
| Delivery performance | On-time rates, delivery-time distributions, and review-score comparisons |
| Cost simulator | Estimated savings for different targeting and reduction assumptions |

Use the sidebar to filter by purchase year, customer state, and order status. Cost, geography, and delivery reports can be exported as CSV.

The dashboard reports historical analytics. The prediction models in the notebooks are separate and are not currently connected to the app.

## Analysis workflow

The notebooks are ordered to follow the analysis from data exploration through optimization:

1. `01_dataset_understanding_shipping_analysis.ipynb` — explore the source data and shipping costs.
2. `02_delivery_analysis.ipynb` — examine delivery times and late orders.
3. `03_geo_analysis.ipynb` — analyze state and geographic patterns.
4. `04_ml_delay_prediction.ipynb` — experiment with delivery-delay classification.
5. `05_delivery_time_prediction.ipynb` — model delivery duration.
6. `06_logistics_cost_optimization.ipynb` — explore logistics-cost reduction scenarios.

Generated charts and summary exports are stored in `graphs/`.

## Data

Download the [Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) and place its CSV files in a `dataset/` folder at the project root.

The dashboard requires:

- `olist_orders_dataset.csv`
- `olist_order_items_dataset.csv`
- `olist_products_dataset.csv`
- `olist_customers_dataset.csv`

These optional files add analysis detail when available:

- `product_category_name_translation.csv` — English product category names.
- `olist_sellers_dataset.csv` — seller state and interstate comparisons.
- `olist_order_reviews_dataset.csv` — customer review analysis.

The dashboard does not read the geolocation CSV or generated files in `graphs/`.

> **Data and Git:** `dataset/` is excluded by `.gitignore`. A deployment must still have access to the required CSVs at runtime. Only publish raw data to a repository if you are comfortable sharing it; files in a public repository are publicly downloadable.

## Run the dashboard locally

Use Python 3.10 or newer. Clone the repository and open its project folder:

```powershell
git clone https://github.com/PrekshaSanghadia/-olist-ecommerce-data-analysis.git
Set-Location .\-olist-ecommerce-data-analysis
```

Create a virtual environment, install the dashboard dependencies, and run Streamlit:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

On macOS or Linux, activate the environment with:

```bash
source .venv/bin/activate
```

The app loads its data from `dataset/`. It shows an error if a required CSV is missing.

## Deploy to Render

The dashboard is deployed at [olist-ecommerce-data-analysis.onrender.com](https://olist-ecommerce-data-analysis.onrender.com).

To create or update a Render deployment:

1. Push the app files and the required data files to a GitHub branch.
2. In Render, create a **Web Service** and connect the repository and branch.
3. Set the build command to:

   ```text
   pip install -r requirements.txt
   ```

4. Set the start command to:

   ```text
   streamlit run app.py --server.address 0.0.0.0 --server.port $PORT
   ```

5. Leave the root directory blank, deploy, and open the URL Render provides.

Since `dataset/` is Git-ignored, ensure the required CSVs are made available to Render. The geolocation CSV is not needed by the dashboard.

## Project structure

```text
app.py                 Streamlit dashboard
requirements.txt       Dashboard dependencies
.streamlit/config.toml Dashboard theme
dataset/               Olist source CSV files (ignored by Git)
notebooks/             Analysis and modeling notebooks
graphs/                Generated charts and summary CSVs
```
