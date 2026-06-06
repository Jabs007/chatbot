import json
from app.lib.semantic import DatabaseMapBuilder

if __name__ == "__main__":
    # Load your Superset dashboard JSON (document index 1)
    with open("dashboard_21_trans_nzoia_phc_performance_dashboard.json", "r") as f:
        dashboard_data = json.load(f)

    # Build the semantic map
    builder = DatabaseMapBuilder()
    db_map = builder.build_from_superset_dashboard(dashboard_data)

    # Save it
    builder.save_map("database_semantic_map.json")
