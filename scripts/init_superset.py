"""
Initialize Superset with ClickHouse database, datasets, charts, and dashboard.

Run this AFTER Superset is up and initialized (init.sh has been run).
Usage: python scripts/init_superset.py
"""
import requests
import json
import time
import os

SUPERSET_URL = os.getenv("SUPERSET_URL", "http://localhost:8088")
CLICKHOUSE_HOST = os.getenv("CLICKHOUSE_HOST", "clickhouse")
CLICKHOUSE_PORT = os.getenv("CLICKHOUSE_PORT", "8123")
ADMIN_USER = os.getenv("SUPERSET_ADMIN_USER", "admin")
ADMIN_PASS = os.getenv("SUPERSET_ADMIN_PASS", "admin")


def api_post(path, data, token=None):
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    url = f"{SUPERSET_URL}{path}"
    resp = requests.post(url, json=data, headers=headers)
    return resp


def api_get(path, token=None):
    headers = {"Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    url = f"{SUPERSET_URL}{path}"
    resp = requests.get(url, headers=headers)
    return resp


def login():
    resp = api_post("/api/v1/security/login", {
        "username": ADMIN_USER,
        "password": ADMIN_PASS,
        "provider": "db",
        "refresh": True,
    })
    resp.raise_for_status()
    return resp.json()["access_token"]


def get_or_create_database(token):
    # Check if database already exists
    resp = api_get("/api/v1/database/", token)
    databases = resp.json().get("result", [])
    for db in databases:
        if "clickhouse" in db.get("database_name", "").lower():
            print(f"  Database already exists: {db['database_name']} (ID: {db['id']})")
            return db["id"]

    resp = api_post("/api/v1/database/", {
        "database_name": "PHC ClickHouse",
        "sqlalchemy_uri": f"clickhousedb://default:@clickhouse:8123/default",
        "expose_in_sqllab": True,
        "allow_dml": False,
        "allow_run_async": True,
        "extra": json.dumps({
            "allows_virtual_table_explore": True,
            "metadata_params": {},
            "engine_params": {},
        }),
    }, token)
    resp.raise_for_status()
    db_id = resp.json()["id"]
    print(f"  Created database: PHC ClickHouse (ID: {db_id})")
    return db_id


def get_or_create_dataset(token, db_id, table_name):
    resp = api_get("/api/v1/dataset/", token)
    datasets = resp.json().get("result", [])
    for ds in datasets:
        if ds.get("table_name") == table_name:
            print(f"  Dataset already exists: {table_name} (ID: {ds['id']})")
            return ds["id"]

    resp = api_post("/api/v1/dataset/", {
        "database": db_id,
        "table_name": table_name,
        "sql": "",
        "schema": "default",
    }, token)
    resp.raise_for_status()
    ds_id = resp.json()["id"]
    print(f"  Created dataset: {table_name} (ID: {ds_id})")
    return ds_id


def create_chart(token, dataset_id, slice_name, viz_type, params):
    payload = {
        "datasource_id": dataset_id,
        "datasource_type": "table",
        "slice_name": slice_name,
        "viz_type": viz_type,
        "params": json.dumps(params),
    }
    resp = api_post("/api/v1/chart/", payload, token)
    if resp.status_code == 201:
        chart_id = resp.json()["id"]
        print(f"  Created chart: {slice_name} (ID: {chart_id})")
        return chart_id
    else:
        print(f"  Failed to create chart '{slice_name}': {resp.status_code} {resp.text[:200]}")
        return None


def create_dashboard(token, title, chart_ids):
    resp = api_get("/api/v1/dashboard/", token)
    dashboards = resp.json().get("result", [])
    for d in dashboards:
        if d.get("dashboard_title") == title:
            print(f"  Dashboard already exists: {title} (ID: {d['id']})")
            return d["id"]

    # Create dashboard
    resp = api_post("/api/v1/dashboard/", {
        "dashboard_title": title,
        "slug": title.lower().replace(" ", "_"),
    }, token)
    resp.raise_for_status()
    dash_id = resp.json()["id"]
    print(f"  Created dashboard: {title} (ID: {dash_id})")

    # Build position JSON with all charts
    positions = {"DASHBOARD_VERSION_KEY": "v2"}
    for i, cid in enumerate(chart_ids):
        if cid:
            col = i % 3
            row = i // 3
            child_id = f"CHART-{cid}"
            position = {
                "type": "CHART",
                "id": child_id,
                "children": [],
                "meta": {
                    "width": 6,
                    "height": 32,
                    "chartId": cid,
                },
                "col": col * 6 + 1,
                "row": row * 34 + 1,
                "parent_id": "ROOT",
            }
            positions[child_id] = position

    # Update dashboard with positions
    payload = {
        "positions": json.dumps(positions),
        "dashboard_title": title,
    }
    resp = requests.put(
        f"{SUPERSET_URL}/api/v1/dashboard/{dash_id}",
        json=payload,
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
    )
    resp.raise_for_status()
    print(f"  Updated dashboard with {len(chart_ids)} charts")
    return dash_id


def main():
    print("Waiting for Superset to be ready...")
    for i in range(30):
        try:
            r = requests.get(f"{SUPERSET_URL}/api/v1/dashboard/", timeout=5)
            if r.status_code in (200, 401):
                print("  Superset is ready!")
                break
        except requests.ConnectionError:
            pass
        time.sleep(2)
    else:
        print("Superset did not become ready in time.")
        return

    print("Logging in...")
    token = login()
    print(f"  Got access token")

    print("Setting up database...")
    db_id = get_or_create_database(token)

    print("Setting up datasets...")
    ds_main = get_or_create_dataset(token, db_id, "phc_imputed_scores_1")
    ds_dhis = get_or_create_dataset(token, db_id, "Subcounty_phc_dhis")

    print("Creating charts...")
    charts = []
    charts.append(create_chart(token, ds_main,
        "Average PHC Score by Sub County", "dist_bar",
        {
            "metrics": [{
                "expressionType": "SIMPLE",
                "column": {"column_name": "overall_score"},
                "aggregate": "AVG",
                "label": "Avg Score",
            }],
            "groupby": ["Sub_County"],
            "adhoc_filters": [{
                "clause": "WHERE",
                "expressionType": "SIMPLE",
                "operator": "==",
                "subject": "County",
                "comparator": "Nakuru County",
            }],
            "row_limit": 10000,
        }
    ))
    charts.append(create_chart(token, ds_main,
        "Monthly Performance Trend (All Counties)", "line",
        {
            "metrics": [{
                "expressionType": "SIMPLE",
                "column": {"column_name": "overall_score"},
                "aggregate": "AVG",
                "label": "Avg Overall Score",
            }],
            "groupby": ["month_name"],
            "adhoc_filters": [],
            "row_limit": 10000,
        }
    ))
    charts.append(create_chart(token, ds_main,
        "Facility Level Distribution", "pie",
        {
            "metrics": [{
                "expressionType": "SIMPLE",
                "column": {"column_name": "overall_score"},
                "aggregate": "COUNT",
                "label": "Facility Count",
            }],
            "groupby": ["hf_level"],
            "adhoc_filters": [],
        }
    ))
    charts.append(create_chart(token, ds_main,
        "Trans Nzoia Sub County Comparison", "dist_bar",
        {
            "metrics": [{
                "expressionType": "SIMPLE",
                "column": {"column_name": "overall_score"},
                "aggregate": "AVG",
                "label": "Avg Score",
            }],
            "groupby": ["Sub_County"],
            "adhoc_filters": [{
                "clause": "WHERE",
                "expressionType": "SIMPLE",
                "operator": "==",
                "subject": "County",
                "comparator": "Trans Nzoia County",
            }],
            "row_limit": 10000,
        }
    ))
    charts.append(create_chart(token, ds_main,
        "ANC Coverage by Sub County", "dist_bar",
        {
            "metrics": [{
                "expressionType": "SIMPLE",
                "column": {"column_name": "anc_coverage"},
                "aggregate": "AVG",
                "label": "Avg ANC Coverage",
            }],
            "groupby": ["Sub_County"],
            "adhoc_filters": [],
            "row_limit": 10000,
        }
    ))
    charts.append(create_chart(token, ds_main,
        "Immunization Coverage Monthly Trend", "line",
        {
            "metrics": [{
                "expressionType": "SIMPLE",
                "column": {"column_name": "immunization_coverage"},
                "aggregate": "AVG",
                "label": "Avg Immunization Coverage",
            }],
            "groupby": ["month_name"],
            "adhoc_filters": [],
            "row_limit": 10000,
        }
    ))
    charts.append(create_chart(token, ds_main,
        "Health Facility Ownership Breakdown", "pie",
        {
            "metrics": [{
                "expressionType": "SIMPLE",
                "column": {"column_name": "overall_score"},
                "aggregate": "COUNT",
                "label": "Count",
            }],
            "groupby": ["hf_owner"],
            "adhoc_filters": [],
        }
    ))
    charts.append(create_chart(token, ds_dhis,
        "DHIS2 ANC Visits by Sub County", "dist_bar",
        {
            "metrics": [{
                "expressionType": "SIMPLE",
                "column": {"column_name": "anc_visits"},
                "aggregate": "SUM",
                "label": "Total ANC Visits",
            }],
            "groupby": ["Sub_County"],
            "adhoc_filters": [],
            "row_limit": 10000,
        }
    ))
    charts.append(create_chart(token, ds_main,
        "Comparison by Managing Authority", "dist_bar",
        {
            "metrics": [{
                "expressionType": "SIMPLE",
                "column": {"column_name": "overall_score"},
                "aggregate": "AVG",
                "label": "Avg Score",
            }],
            "groupby": ["Managing_authority"],
            "adhoc_filters": [],
            "row_limit": 10000,
        }
    ))
    charts.append(create_chart(token, ds_main,
        "Sanitation & Nutrition Scores by County", "dist_bar",
        {
            "metrics": [
                {
                    "expressionType": "SIMPLE",
                    "column": {"column_name": "sanitation_score"},
                    "aggregate": "AVG",
                    "label": "Avg Sanitation",
                },
                {
                    "expressionType": "SIMPLE",
                    "column": {"column_name": "nutrition_score"},
                    "aggregate": "AVG",
                    "label": "Avg Nutrition",
                },
            ],
            "groupby": ["County"],
            "adhoc_filters": [],
            "row_limit": 10000,
        }
    ))

    valid_charts = [c for c in charts if c is not None]
    if valid_charts:
        print("Creating dashboard...")
        create_dashboard(token, "PHC Performance Dashboard", valid_charts)

    print("\nDone! Superset is set up with:")
    print(f"  - ClickHouse database connected")
    print(f"  - 2 datasets (phc_imputed_scores_1, Subcounty_phc_dhis)")
    print(f"  - {len(valid_charts)} charts")
    print(f"  - PHC Performance Dashboard")
    print(f"\nSupester UI: {SUPERSET_URL}  (login: {ADMIN_USER} / {ADMIN_PASS})")


if __name__ == "__main__":
    main()
