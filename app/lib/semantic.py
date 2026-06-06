import re
from collections import defaultdict
from typing import Dict, List, Optional, Any, Literal
from pydantic import BaseModel
import json
from sentence_transformers import SentenceTransformer
import sqlglot
from sqlglot import exp


# Pydantic Models
class TableMetadata(BaseModel):
    table_name: str
    table_type: Literal["data", "geometry", "lookup", "unknown"] = "unknown"
    primary_use: str
    common_columns: List[str]
    sample_queries: List[str]
    related_charts: List[str]
    key_metrics: List[str]
    join_patterns: Dict[str, str]
    usage_context: Dict[str, Any] = {}  # New: stores usage statistics
    query_warning: Optional[str] = None  # New: warnings for misuse


class ColumnMetadata(BaseModel):
    column_name: str
    table_name: str
    data_type: str
    description: str
    role: Literal["metric", "dimension", "coordinate", "geometry", "other"] = "other"
    common_values: List[str]
    used_in_filters: bool
    used_in_aggregations: List[str]
    natural_language_aliases: List[str]


class QueryPattern(BaseModel):
    pattern_name: str
    template_query: str
    required_tables: List[str]
    example_questions: List[str]
    chart_ids: List[int]


class DatabaseSemanticMap(BaseModel):
    tables: Dict[str, TableMetadata]
    columns: Dict[str, List[ColumnMetadata]]
    query_patterns: List[QueryPattern]
    embeddings: Optional[Dict[str, List[float]]] = None


class DatabaseMapBuilder:
    """Builds a validated semantic database map from Superset metadata."""

    # Only include actual data tables - exclude geometry tables
    VALID_TABLES = {"phc_imputed_scores_1", "Subcounty_phc_dhis"}

    # Tables to completely ignore (even if found in queries)
    EXCLUDED_TABLES = {"geojson_features_output"}

    # Define geometry/mapping tables (for reference only)
    GEOMETRY_TABLES = {"geojson_features_output"}

    # Define geometry-related column patterns
    GEOMETRY_COLUMNS = {
        "geojson",
        "geometry",
        "wkt",
        "shape",
        "polygon",
        "multipolygon",
        "coordinates",
        "boundary",
        "shapename",
        "geom",
    }

    def __init__(self):
        self.model = SentenceTransformer("all-MiniLM-L6-v2")
        self.db_map = DatabaseSemanticMap(tables={}, columns={}, query_patterns=[])

    def extract_tables_from_query(self, query: str) -> List[str]:
        """
        Extracts real physical table names from a SQL query using sqlglot parser.
        This properly handles CTEs, subqueries, and complex SQL patterns.

        Returns:
            List of real table names (excluding CTEs and aliases)
        """
        try:
            # Parse the query - try multiple dialects for robustness
            parsed = None
            for dialect in ["clickhouse", "postgres", "mysql", None]:
                try:
                    parsed = sqlglot.parse_one(query, dialect=dialect)
                    break
                except:
                    continue

            if not parsed:
                print(f"Warning: Could not parse query, falling back to regex")
                return self._fallback_table_extraction(query)

            # Extract CTE names
            cte_names = set()
            for cte in parsed.find_all(exp.CTE):
                if cte.alias:
                    cte_names.add(cte.alias.lower())

            # Extract all table references
            all_tables = set()
            for table in parsed.find_all(exp.Table):
                table_name = table.name
                if table_name:
                    all_tables.add(table_name.lower())

            # Filter out CTEs to get real tables
            real_tables = all_tables - cte_names

            # Filter to only valid tables
            valid_real_tables = [t for t in real_tables if t in self.VALID_TABLES]

            return valid_real_tables

        except Exception as e:
            print(f"Error parsing query with sqlglot: {e}")
            print(f"Falling back to regex-based extraction")
            return self._fallback_table_extraction(query)

    def _fallback_table_extraction(self, query: str) -> List[str]:
        """
        Fallback method using improved regex when sqlglot fails.
        This is a safety net for edge cases.
        """
        # Extract CTEs from WITH clause
        cte_names = set()
        with_match = re.search(
            r"WITH\s+(?:RECURSIVE\s+)?(.*?)(?=\bSELECT\b)",
            query,
            re.IGNORECASE | re.DOTALL,
        )

        if with_match:
            with_clause = with_match.group(1)
            # Find all CTE names (word followed by AS and opening parenthesis)
            cte_pattern = r"\b(\w+)\s+AS\s*\("
            cte_names = set(re.findall(cte_pattern, with_clause, re.IGNORECASE))

        # Extract potential tables from FROM and JOIN clauses
        potential_tables = set(
            re.findall(r"(?:FROM|JOIN)\s+(\w+)", query, re.IGNORECASE)
        )

        # Remove CTEs and convert to lowercase for comparison
        real_tables = {t.lower() for t in potential_tables - cte_names}

        # Filter to only valid tables
        valid_real_tables = [t for t in real_tables if t in self.VALID_TABLES]

        return valid_real_tables

    def analyze_query_context(self, query: str, tables: List[str]) -> Dict[str, Any]:
        """
        Analyze how tables are used in the query to determine if they're
        used appropriately (e.g., geometry tables should only be in JOINs).
        """
        context = {
            "tables_in_from": set(),
            "tables_in_join": set(),
            "has_aggregations": False,
            "has_group_by": False,
            "geometry_table_misuse": [],
        }

        query_upper = query.upper()

        # Find tables in FROM clause
        from_matches = re.findall(r"FROM\s+(\w+)", query, re.IGNORECASE)
        context["tables_in_from"] = set(t.lower() for t in from_matches)

        # Find tables in JOIN clause
        join_matches = re.findall(r"JOIN\s+(\w+)", query, re.IGNORECASE)
        context["tables_in_join"] = set(t.lower() for t in join_matches)

        # Check for aggregations
        context["has_aggregations"] = bool(
            re.search(r"\b(AVG|SUM|COUNT|MIN|MAX)\s*\(", query, re.IGNORECASE)
        )

        # Check for GROUP BY
        context["has_group_by"] = bool(
            re.search(r"\bGROUP\s+BY\b", query, re.IGNORECASE)
        )

        # Check for geometry table misuse
        for table in tables:
            if table in self.GEOMETRY_TABLES:
                # Geometry tables should only be in JOINs, not primary FROM
                if table in context["tables_in_from"]:
                    context["geometry_table_misuse"].append(
                        {
                            "table": table,
                            "issue": "geometry_table_in_from_clause",
                            "message": f"Table '{table}' is a geometry table and should only be used in JOINs for mapping, not as the primary data source",
                        }
                    )

        return context

    def extract_columns_from_query(self, query: str) -> Dict[str, Any]:
        """Extract column usage information from query."""
        columns_info = {
            "selected": set(),
            "filtered": set(),
            "aggregated": [],
            "grouped": set(),
        }

        # Extract selected columns
        select_match = re.search(
            r"SELECT\s+(.*?)\s+FROM", query, re.IGNORECASE | re.DOTALL
        )
        if select_match:
            columns_info["selected"] = set(
                re.findall(r"\b([a-zA-Z_][a-zA-Z0-9_]*)\b", select_match.group(1))
            )

        # Extract filtered columns
        where_match = re.search(
            r"WHERE\s+(.*?)(?:GROUP|ORDER|LIMIT|$)", query, re.IGNORECASE | re.DOTALL
        )
        if where_match:
            columns_info["filtered"] = set(
                re.findall(r"\b([a-zA-Z_][a-zA-Z0-9_]*)\b", where_match.group(1))
            )

        # Extract aggregated columns
        agg_functions = ["AVG", "SUM", "COUNT", "MIN", "MAX", "ROUND"]
        for func in agg_functions:
            pattern = rf"{func}\s*\(\s*([\w\.]*)\s*\)"
            matches = re.findall(pattern, query, re.IGNORECASE)
            columns_info["aggregated"].extend([(func, col) for col in matches if col])

        # Extract grouped columns
        group_match = re.search(
            r"GROUP\s+BY\s+(.*?)(?:ORDER|HAVING|LIMIT|$)",
            query,
            re.IGNORECASE | re.DOTALL,
        )
        if group_match:
            columns_info["grouped"] = set(
                re.findall(r"\b([a-zA-Z_][a-zA-Z0-9_]*)\b", group_match.group(1))
            )

        return columns_info

    def classify_table_type(
        self, table_name: str, columns: List[str], usage_context: Dict[str, Any]
    ) -> str:
        """
        Classify table type based on name, columns, and usage patterns.
        """
        table_lower = table_name.lower()
        columns_lower = [c.lower() for c in columns]

        # Check if it's a known geometry table
        if table_name in self.GEOMETRY_TABLES:
            return "geometry"

        # Check for geometry-related columns
        geometry_cols = [
            c for c in columns_lower if any(geo in c for geo in self.GEOMETRY_COLUMNS)
        ]

        if geometry_cols:
            # If most columns are geometry-related, it's a geometry table
            if len(geometry_cols) / len(columns_lower) > 0.3:
                return "geometry"

        # Check usage patterns
        if usage_context.get("only_used_in_joins", False):
            return "lookup"

        # Check for metric/score columns (indicates data table)
        metric_keywords = ["score", "ratio", "percentage", "count", "total", "avg"]
        has_metrics = any(
            any(keyword in col for keyword in metric_keywords) for col in columns_lower
        )

        if has_metrics:
            return "data"

        # Default to data if used in aggregations
        if usage_context.get("used_in_aggregations", False):
            return "data"

        return "unknown"

    def build_from_superset_dashboard(self, dashboard_data: Dict[str, Any]):
        """Build semantic map from Superset dashboard data."""
        table_usage = defaultdict(
            lambda: {
                "queries": [],
                "charts": [],
                "columns": defaultdict(
                    lambda: {
                        "filters": 0,
                        "aggregations": [],
                        "selections": 0,
                        "groups": 0,
                    }
                ),
                "usage_stats": {
                    "in_from_clause": 0,
                    "in_join_clause": 0,
                    "with_aggregations": 0,
                    "with_group_by": 0,
                    "misuse_warnings": [],
                },
            }
        )

        skipped_charts = []
        processed_charts = []

        for chart in dashboard_data.get("charts", []):
            query = chart.get("data", {}).get("query", "")
            chart_name = chart.get("chart_name", "Unknown")

            if not query:
                continue

            tables = self.extract_tables_from_query(query)

            if not tables:
                skipped_charts.append(chart_name)
                print(f"Skipping chart '{chart_name}' - no valid tables found")
                continue

            # Analyze query context
            query_context = self.analyze_query_context(query, tables)

            # Process valid charts
            processed_charts.append(chart_name)
            columns_info = self.extract_columns_from_query(query)

            for table in tables:
                table_usage[table]["queries"].append(query)
                table_usage[table]["charts"].append(chart_name)

                # Update usage statistics
                if table in query_context["tables_in_from"]:
                    table_usage[table]["usage_stats"]["in_from_clause"] += 1
                if table in query_context["tables_in_join"]:
                    table_usage[table]["usage_stats"]["in_join_clause"] += 1
                if query_context["has_aggregations"]:
                    table_usage[table]["usage_stats"]["with_aggregations"] += 1
                if query_context["has_group_by"]:
                    table_usage[table]["usage_stats"]["with_group_by"] += 1

                # Track misuse warnings
                for warning in query_context["geometry_table_misuse"]:
                    if warning["table"] == table:
                        table_usage[table]["usage_stats"]["misuse_warnings"].append(
                            {
                                "chart": chart_name,
                                "issue": warning["issue"],
                                "message": warning["message"],
                            }
                        )

                # Track column usage
                for col in columns_info["selected"]:
                    table_usage[table]["columns"][col]["selections"] += 1
                for col in columns_info["filtered"]:
                    table_usage[table]["columns"][col]["filters"] += 1
                for col in columns_info["grouped"]:
                    table_usage[table]["columns"][col]["groups"] += 1
                for func, col in columns_info["aggregated"]:
                    if col:
                        table_usage[table]["columns"][col]["aggregations"].append(func)

        # Build table metadata with type classification
        for table_name, usage in table_usage.items():
            columns = list(usage["columns"].keys())
            usage_stats = usage["usage_stats"]

            # Determine if table is only used in joins
            only_in_joins = (
                usage_stats["in_join_clause"] > 0 and usage_stats["in_from_clause"] == 0
            )

            usage_context = {
                "only_used_in_joins": only_in_joins,
                "used_in_aggregations": usage_stats["with_aggregations"] > 0,
                "used_with_group_by": usage_stats["with_group_by"] > 0,
            }

            # Classify table type
            table_type = self.classify_table_type(table_name, columns, usage_context)

            # Generate warning for geometry tables
            query_warning = None
            if table_type == "geometry" and usage_stats["misuse_warnings"]:
                query_warning = (
                    f"⚠️ WARNING: '{table_name}' is a geometry/mapping table. "
                    f"It should ONLY be used in JOIN clauses to add geographic boundaries. "
                    f"Do NOT query it directly for metrics or aggregate data. "
                    f"Always JOIN it to a data table like 'phc_imputed_scores_1'."
                )

            self.db_map.tables[table_name] = TableMetadata(
                table_name=table_name,
                table_type=table_type,
                primary_use=self._infer_table_purpose(
                    table_name, usage["charts"], table_type
                ),
                common_columns=columns,
                sample_queries=list(set(usage["queries"]))[:3],
                related_charts=list(set(usage["charts"])),
                key_metrics=list(
                    set([chart.split("(")[0].strip() for chart in usage["charts"]])
                ),
                join_patterns={},
                usage_context={
                    "from_clause_count": usage_stats["in_from_clause"],
                    "join_clause_count": usage_stats["in_join_clause"],
                    "aggregation_count": usage_stats["with_aggregations"],
                    "group_by_count": usage_stats["with_group_by"],
                },
                query_warning=query_warning,
            )

            # Build column metadata
            self.db_map.columns[table_name] = []
            for col_name, col_usage in usage["columns"].items():
                role, description = self._classify_column(
                    col_name, col_usage, table_type
                )
                self.db_map.columns[table_name].append(
                    ColumnMetadata(
                        column_name=col_name,
                        table_name=table_name,
                        data_type="inferred",
                        description=description,
                        role=role,
                        common_values=[],
                        used_in_filters=col_usage["filters"] > 0,
                        used_in_aggregations=list(set(col_usage["aggregations"])),
                        natural_language_aliases=[col_name.replace("_", " ")],
                    )
                )

        self._generate_embeddings()

        # Print detailed summary
        self._print_summary(processed_charts, skipped_charts, table_usage)

        return self.db_map

    def _classify_column(
        self, col_name: str, usage: Dict, table_type: str
    ) -> tuple[str, str]:
        """Classify column role and generate description."""
        col_lower = col_name.lower()

        # Geometry columns
        if any(geo in col_lower for geo in self.GEOMETRY_COLUMNS):
            return "geometry", f"Geographic boundary/shape data ({col_name})"

        # Coordinate columns
        if col_lower in ["lat", "lon", "latitude", "longitude"]:
            return "coordinate", f"Geographic coordinate ({col_name})"

        # Dimension columns
        if col_lower in [
            "county",
            "sub_county",
            "ward",
            "facility_name",
            "level",
            "owner",
            "hf_owner",
            "hf_level",
            "managing_authority",
            "level_of_care",
            "score_label",
            "month_name",
            "yearmonth",
            "date",
            "shapename",
        ]:
            return "dimension", f"Categorical dimension for grouping ({col_name})"

        # Metric columns
        if usage["aggregations"]:
            aggs = ", ".join(set(usage["aggregations"]))
            return "metric", f"Numeric metric aggregated with {aggs} ({col_name})"

        # Grouping dimensions
        if usage["groups"] > 0:
            return "dimension", f"Grouping attribute ({col_name})"

        return "other", f"Data column ({col_name})"

    def _infer_table_purpose(
        self, table_name: str, charts: List[str], table_type: str
    ) -> str:
        """Infer the primary purpose of a table from its usage and type."""
        if table_type == "geometry":
            return "Geographic boundary data for mapping visualizations (JOIN only - not for direct queries)"

        context = f"{table_name} " + " ".join(charts)
        context_lower = context.lower()

        if "dhis" in context_lower:
            return "DHIS2 service delivery and health metrics data"
        if any(
            word in context_lower
            for word in ["score", "imputed", "performance", "capacity"]
        ):
            return "Primary health care performance metrics and calculated scores"

        return "General PHC operational data"

    def _generate_embeddings(self):
        """Generate semantic embeddings for tables."""
        self.db_map.embeddings = {}
        for table_name, table_meta in self.db_map.tables.items():
            text = (
                f"Table {table_name} ({table_meta.table_type}): "
                f"used for {table_meta.primary_use}. "
                f"Contains metrics like {' '.join(table_meta.key_metrics[:5])}"
            )
            embedding = self.model.encode([text])[0]
            self.db_map.embeddings[f"table_{table_name}"] = embedding.tolist()

    def _print_summary(
        self, processed_charts: List[str], skipped_charts: List[str], table_usage: Dict
    ):
        """Print detailed summary of the schema building process."""
        print(f"\n{'='*70}")
        print(f"📊 DATABASE SCHEMA ANALYSIS SUMMARY")
        print(f"{'='*70}")

        print(f"\n✓ Successfully processed: {len(processed_charts)} charts")
        print(f"✗ Skipped: {len(skipped_charts)} charts")

        print(f"\n{'─'*70}")
        print(f"📋 TABLES DISCOVERED:")
        print(f"{'─'*70}")

        for table_name, table_meta in self.db_map.tables.items():
            print(f"\n🔹 {table_name}")
            print(f"   Type: {table_meta.table_type.upper()}")
            print(f"   Purpose: {table_meta.primary_use}")
            print(f"   Used in {len(table_meta.related_charts)} charts")
            print(f"   Columns: {len(self.db_map.columns[table_name])}")

            stats = table_meta.usage_context
            print(
                f"   Usage: FROM={stats['from_clause_count']}, "
                f"JOIN={stats['join_clause_count']}, "
                f"AGG={stats['aggregation_count']}"
            )

            if table_meta.query_warning:
                print(f"\n   {table_meta.query_warning}")

        print(f"\n{'='*70}\n")

    def save_map(self, filepath: str):
        """Save the semantic map to a JSON file."""
        with open(filepath, "w") as f:
            json.dump(self.db_map.dict(exclude_none=True), f, indent=2)
        print(f"✓ Semantic map saved to: {filepath}")

    @classmethod
    def load_map(cls, filepath: str) -> DatabaseSemanticMap:
        """Load a semantic map from a JSON file."""
        with open(filepath, "r") as f:
            data = json.load(f)
        return DatabaseSemanticMap(**data)
