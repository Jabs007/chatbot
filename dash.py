#!/usr/bin/env python3
import json
import os
import re
import requests
from time import sleep


BASE_URL = "https://dashboard.statsspeak.co.ke/api/v1"
HEADERS = {"Accept": "application/json", "Content-Type": "application/json"}
OUTPUT_DIR = "dashboards_data"


def slugify(text):
    """Convert a dashboard title into a safe filename."""
    return re.sub(r"[^a-zA-Z0-9_-]", "_", text.lower()).strip("_")


def get_all_dashboards():
    """Fetch all dashboards (public access)."""
    url = f"{BASE_URL}/dashboard/"
    try:
        res = requests.get(url, headers=HEADERS, timeout=10)
        res.raise_for_status()
        dashboards = res.json().get("result", [])
        return [
            {"id": d["id"], "name": d["dashboard_title"]}
            for d in dashboards
            if d.get("id") and d.get("dashboard_title")
        ]
    except Exception as e:
        print(f"❌ Error fetching dashboards: {e}")
        return []


def get_charts_in_dashboard(dashboard_id):
    """Fetch all charts belonging to a specific dashboard."""
    url = f"{BASE_URL}/dashboard/{dashboard_id}"
    try:
        res = requests.get(url, headers=HEADERS, timeout=10)
        res.raise_for_status()
        result = res.json().get("result", {})
        pos_json = result.get("position_json")
        if not pos_json:
            return []
        layout = json.loads(pos_json)
        charts = []
        for comp in layout.values():
            if isinstance(comp, dict):
                meta = comp.get("meta", {})
                if meta.get("chartId") and meta.get("sliceName"):
                    charts.append({"id": meta["chartId"], "name": meta["sliceName"]})
        return charts
    except Exception as e:
        print(f"❌ Error fetching charts for dashboard {dashboard_id}: {e}")
        return []


def get_chart_data(chart_id):
    """Fetch the full data for a chart."""
    url = f"{BASE_URL}/chart/{chart_id}/data"
    try:
        res = requests.get(url, headers=HEADERS, timeout=15)
        res.raise_for_status()
        data = res.json()
        result = data.get("result", [])
        if not result:
            return {"error": "No result key in response"}

        first = result[0] if isinstance(result, list) else result
        return {
            "chart_id": chart_id,
            "status": first.get("status", "unknown"),
            "columns": first.get("colnames", []),
            "row_count": first.get("rowcount", len(first.get("data", []))),
            "data": first.get("data", []),
            "query": first.get("query", ""),
            "cached": first.get("is_cached", False),
        }
    except Exception as e:
        print(f"❌ Error fetching chart {chart_id}: {e}")
        return {"error": str(e)}


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    dashboards = get_all_dashboards()
    if not dashboards:
        print("⚠️ No dashboards found. Exiting.")
        return

    print(f"📊 Found {len(dashboards)} dashboards.")
    for dash in dashboards:
        dash_id = dash["id"]
        dash_name = dash["name"]
        dash_slug = slugify(dash_name)
        filename = f"{OUTPUT_DIR}/dashboard_{dash_id}_{dash_slug}.json"

        print(f"\n🧩 Processing dashboard: {dash_name} (ID: {dash_id})")

        charts = get_charts_in_dashboard(dash_id)
        if not charts:
            print(f"⚠️ No charts found in dashboard '{dash_name}'")
            continue

        dash_data = {
            "dashboard_id": dash_id,
            "dashboard_name": dash_name,
            "charts": [],
        }

        for chart in charts:
            print(f"  ⏳ Fetching chart: {chart['name']} (ID: {chart['id']})")
            chart_data = get_chart_data(chart["id"])
            dash_data["charts"].append(
                {
                    "chart_name": chart["name"],
                    "chart_id": chart["id"],
                    "data": chart_data,
                }
            )
            sleep(0.5)  # avoid rate limits

        with open(filename, "w") as f:
            json.dump(dash_data, f, indent=2)

        print(f"✅ Saved dashboard '{dash_name}' → {filename}")

    print("\n🎯 All dashboards processed successfully!")


if __name__ == "__main__":
    main()
