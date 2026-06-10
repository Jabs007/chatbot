"""
The tools used by the agent
"""

import os
import json
import requests

import re
from langchain_core.tools import tool

import uuid

# Call the LLM to restructure the query
from .ai import get_llm  # Import lazy loader

from app.models.service import WhatsAppBotService

from .pdf_reader import get_model, load_phc_docs, all_chunks, doc_map
from uuid import UUID
from typing import Dict, Any, List, Optional
from pydantic import BaseModel, Field
from sklearn.metrics.pairwise import cosine_similarity

from pydantic import BaseModel, Field
from app.lib.pdf_generator import validate_and_generate_pdf
from app.whatsapp.send import send_whatsapp_document

import clickhouse_connect
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
from .semantic import DatabaseMapBuilder, SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# Lazy model initialization
_model = None

def get_model():
    """Get or create the SentenceTransformer model."""
    global _model
    if _model is None:
        _model = SentenceTransformer("all-MiniLM-L6-v2")
    return _model

# For backward compatibility
def __getattr__(name):
    if name == "model":
        return get_model()


ACCESS_TOKEN = os.environ.get("WHATSAPP_ACCESS_TOKEN", "whatsapp_Access_token")
ID = os.environ.get("PHONE_NUMBER_ID", "your-secret-verify-token")

SUPERSET_BASE_URL = os.getenv(
    "SUPERSET_URL", "https://dashboard.statsspeak.co.ke"
).rstrip("/")


def _get_clickhouse_client():
    return clickhouse_connect.get_client(
        host=os.getenv("CLICKHOUSE_HOST", "91.99.67.159"),
        port=int(os.getenv("CLICKHOUSE_PORT", "8123")),
        username=os.getenv("CLICKHOUSE_USERNAME", "default"),
        password=os.getenv("CLICKHOUSE_PASSWORD", "Statsspeak@123"),
        database="default",
    )


def get_phc_imputed_scores_columns() -> list[str]:
    """Fetch columns from phc_imputed_scores and filter for relevant ones."""
    try:
        client = _get_clickhouse_client()

        # Get table structure
        result = client.query("DESCRIBE TABLE phc_imputed_scores")
        columns = [row[0] for row in result.result_rows]

        # Define exclusion rules
        excluded_prefixes = ("dev_", "tmp_", "dummy_")
        excluded_columns = {"id", "created_at", "updated_at"}  # Exact matches to drop

        filtered_columns = [
            col
            for col in columns
            if not col.startswith(excluded_prefixes) and col not in excluded_columns
        ]

        print(f"Filtered columns: {filtered_columns}")
        return filtered_columns

    except Exception as e:
        print(f"FATAL: Could not fetch columns from phc_imputed_scores: {e}")
        return []


def _get_superset_token() -> str | None:
    """Authenticates with the Superset API and returns an access token."""
    superset_url = f"{SUPERSET_BASE_URL}/api/v1/security/login"
    username = os.getenv("SUPERSET_USERNAME", "admin")
    password = os.getenv("SUPERSET_PASSWORD", "admin")

    if not username or not password:
        print(
            "FATAL: SUPERSET_USERNAME or SUPERSET_PASSWORD environment variables not set."
        )
        return None

    payload = {"username": username, "password": password, "provider": "db"}

    try:
        response = requests.post(superset_url, json=payload, timeout=10)
        response.raise_for_status()  # Raises an HTTPError for bad responses (4xx or 5xx)
        return response.json().get("access_token")
    except requests.exceptions.RequestException as e:
        print(f"FATAL: Could not authenticate with Superset API: {e}")
        return None


def _get_all_dashboards(token: str = None) -> List[Dict[str, Any]]:
    """Fetches a list of all available dashboards (public access)."""
    dashboards_url = f"{SUPERSET_BASE_URL}/api/v1/dashboard/"
    headers = {"Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    try:
        response = requests.get(dashboards_url, headers=headers, timeout=10)
        response.raise_for_status()
        dashboards_data = response.json().get("result", [])
        return [
            {"id": dash["id"], "name": dash["dashboard_title"]}
            for dash in dashboards_data
            if dash.get("id") and dash.get("dashboard_title")
        ]
    except requests.exceptions.RequestException as e:
        print(f"FATAL: Could not fetch dashboards from Superset: {e}")
        return []


# In your tools.py or wherever this function is located


def _get_charts_in_dashboard(dashboard_id: int, token: str = None) -> List[Dict[str, Any]]:
    """Fetches all charts from a specific dashboard ID."""
    charts_url = f"{SUPERSET_BASE_URL}/api/v1/dashboard/{dashboard_id}"
    headers = {"Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    try:
        response = requests.get(charts_url, headers=headers, timeout=10)
        response.raise_for_status()
        position_data_str = response.json().get("result", {}).get("position_json")
        if not position_data_str:
            return []

        layout = json.loads(position_data_str)
        charts = []

        # --- MODIFICATION START ---
        # Search through all components in the layout for a chartId
        for component_data in layout.values():
            # REMOVED: and component_data.get("type") == "CHART"
            if isinstance(component_data, dict):
                meta = component_data.get("meta", {})
                # This is a more reliable check. If it has a chartId and a name, it's a chart.
                if meta.get("chartId") and meta.get("sliceName"):
                    charts.append({"id": meta["chartId"], "name": meta["sliceName"]})
        # --- MODIFICATION END ---

        return charts
    except (requests.exceptions.RequestException, json.JSONDecodeError) as e:
        print(f"FATAL: Could not parse charts from dashboard {dashboard_id}: {e}")
        return []


# ============================================================================
# NEW HELPER FUNCTIONS
# ============================================================================

"""
Tool for restructuring chart SQL queries to match user intent.
Add this to your tools.py file.
"""

from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage
import re


def _extract_query_components(sql_query: str) -> dict:
    """
    Parse SQL query to extract key components for analysis.
    Helps the LLM understand what can be safely modified.
    """
    components = {
        "has_with_clause": bool(re.search(r"\bWITH\b", sql_query, re.IGNORECASE)),
        "has_group_by": bool(re.search(r"\bGROUP\s+BY\b", sql_query, re.IGNORECASE)),
        "has_aggregations": bool(
            re.search(r"\b(AVG|SUM|COUNT|MIN|MAX|ROUND)\s*\(", sql_query, re.IGNORECASE)
        ),
        "main_table": None,
        "filters": [],
    }

    # Try to identify main table (simplified - looks for FROM clause)
    from_match = re.search(r"\bFROM\s+(\w+)", sql_query, re.IGNORECASE)
    if from_match:
        components["main_table"] = from_match.group(1)

    # Identify WHERE conditions
    where_match = re.search(
        r"\bWHERE\s+(.*?)(?:\bGROUP|\bORDER|\bLIMIT|$)",
        sql_query,
        re.IGNORECASE | re.DOTALL,
    )
    if where_match:
        components["filters"] = where_match.group(1).strip()

    return components


def _get_chart_data(chart_id: int, token=None) -> str:
    """
    Enhanced version: Returns chart data AND the original SQL query.
    The agent can then decide whether to use the data as-is or restructure the query.
    """
    data_url = f"{SUPERSET_BASE_URL}/api/v1/chart/{chart_id}/data"
    headers = {
        "Accept": "application/json",
        "Content-Type": "application/json",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"

    try:
        response = requests.get(data_url, headers=headers, timeout=15)
        response.raise_for_status()
        full_response = response.json()

        result = full_response.get("result", [])
        if not result:
            return "Error: No data found in the chart response."

        first_result = result[0] if isinstance(result, list) else result

        if first_result.get("status") != "success":
            error_msg = first_result.get("error", "Unknown error occurred")
            return f"Error: Chart query failed - {error_msg}"

        chart_data = first_result.get("data", [])
        colnames = first_result.get("colnames", [])
        rowcount = first_result.get("rowcount", len(chart_data))
        original_sql_query = first_result.get("query", "").strip()

        # ================================================================
        # DETECTION: Is this aggregate-only data?
        # ================================================================
        is_aggregate_only = len(chart_data) <= 1

        # Check for dimension columns
        dimension_indicators = [
            "sub_county",
            "subcounty",
            "facility",
            "ward",
            "month",
            "date",
        ]
        has_dimensions = any(
            any(indicator in col.lower() for indicator in dimension_indicators)
            for col in colnames
        )

        if len(chart_data) > 1 and has_dimensions:
            is_aggregate_only = False

        formatted_data = {
            "chart_id": chart_id,
            "status": "success",
            "row_count": rowcount,
            "columns": colnames,
            "data": chart_data,
            "is_aggregate_only": is_aggregate_only,  # Flag for the agent
            "query_info": {
                "cached": first_result.get("is_cached", False),
                "cache_timeout": first_result.get("cache_timeout"),
                "sql_query": original_sql_query,
            },
        }

        # Create human-readable summary with guidance
        summary_lines = [
            f"Chart Data for ID {chart_id}:",
            f"- Found {rowcount} rows with columns: {', '.join(colnames)}",
        ]

        # Add guidance if this is aggregate data
        if is_aggregate_only:
            summary_lines.append("")
            summary_lines.append(
                "⚠️ NOTICE: This chart returns only aggregate data (single average/total)."
            )
            summary_lines.append(
                "If the user wants detailed breakdown (by subcounty, facility, etc.):"
            )
            summary_lines.append("1. Call 'restructure_chart_query_tool' with:")
            summary_lines.append(
                "   - original_query: (from query_info.sql_query below)"
            )
            summary_lines.append(
                "   - user_intent: (e.g., 'by subcounty', 'monthly trend')"
            )
            summary_lines.append(
                "2. Execute the restructured query using 'clickhouse_tool'"
            )

        summary_lines.append("")

        # Add sample of the data
        sample_size = min(5, len(chart_data))
        if sample_size > 0:
            summary_lines.append("Sample data:")
            for i in range(sample_size):
                row = chart_data[i]
                row_desc = ", ".join(
                    [f"{col}: {row.get(col, 'N/A')}" for col in colnames[:3]]
                )
                summary_lines.append(f"  Row {i+1}: {row_desc}")

            if len(chart_data) > sample_size:
                summary_lines.append(
                    f"  ... and {len(chart_data) - sample_size} more rows"
                )

        summary_lines.append("")
        summary_lines.append("Full data:")
        summary_lines.append(json.dumps(formatted_data, indent=2, default=str))

        return "\n".join(summary_lines)

    except requests.exceptions.RequestException as e:
        print(f"FATAL: Could not retrieve data for chart {chart_id}: {e}")
        return f"Error: Could not retrieve data for chart ID {chart_id}. Request failed: {str(e)}"
    except json.JSONDecodeError as e:
        print(f"FATAL: Could not parse JSON response for chart {chart_id}: {e}")
        return f"Error: Invalid JSON response from chart ID {chart_id}."
    except Exception as e:
        print(f"FATAL: Unexpected error for chart {chart_id}: {e}")
        return f"Error: Unexpected error occurred while processing chart ID {chart_id}: {str(e)}"


def _extract_query_components(sql_query: str) -> dict:
    """
    Parse SQL query to extract key components for analysis.
    Helps the LLM understand what can be safely modified.
    """
    components = {
        "has_with_clause": bool(re.search(r"\bWITH\b", sql_query, re.IGNORECASE)),
        "has_group_by": bool(re.search(r"\bGROUP\s+BY\b", sql_query, re.IGNORECASE)),
        "has_aggregations": bool(
            re.search(r"\b(AVG|SUM|COUNT|MIN|MAX|ROUND)\s*\(", sql_query, re.IGNORECASE)
        ),
        "main_table": None,
        "filters": [],
    }

    # Try to identify main table (simplified - looks for FROM clause)
    from_match = re.search(r"\bFROM\s+(\w+)", sql_query, re.IGNORECASE)
    if from_match:
        components["main_table"] = from_match.group(1)

    # Identify WHERE conditions
    where_match = re.search(
        r"\bWHERE\s+(.*?)(?:\bGROUP|\bORDER|\bLIMIT|$)",
        sql_query,
        re.IGNORECASE | re.DOTALL,
    )
    if where_match:
        components["filters"] = where_match.group(1).strip()

    return components


def _test_query_execution(sql_query: str) -> dict:
    """
    Execute query against ClickHouse and return full results.
    Returns success status and either complete data or error message.
    """
    try:
        client = _get_clickhouse_client()

        result = client.query(sql_query)

        if result.result_rows:
            columns = result.column_names
            rows = result.result_rows

            return {
                "success": True,
                "row_count": len(rows),
                "columns": columns,
                "data": [
                    dict(zip(columns, row)) for row in rows
                ],  # Full data, not just sample
            }
        else:
            return {
                "success": True,
                "row_count": 0,
                "columns": [],
                "data": [],
                "message": "Query executed but returned no rows",
            }

    except Exception as e:
        error_msg = str(e)

        # Extract helpful error information
        error_type = "Unknown error"
        if "UNKNOWN_TABLE" in error_msg:
            error_type = "Unknown table"
        elif (
            "UNKNOWN_IDENTIFIER" in error_msg
            or "UNKNOWN_EXPRESSION_IDENTIFIER" in error_msg
        ):
            error_type = "Unknown column"
        elif "Syntax error" in error_msg or "SYNTAX_ERROR" in error_msg:
            error_type = "SQL syntax error"
        elif "expected" in error_msg.lower():
            error_type = "SQL syntax error"

        return {"success": False, "error_type": error_type, "error_message": error_msg}


@tool
def restructure_chart_query_tool(original_query: str, user_intent: str) -> str:
    """
    Intelligently restructures a chart's SQL query and executes it to get detailed data.

    **SELF-HEALING & SELF-EXECUTING**: This tool automatically:
    1. Restructures the query based on user intent
    2. Tests the query against the database
    3. Fixes any errors (up to 3 attempts)
    4. Returns the actual data results

    Use this tool when:
    - A chart query returns only aggregate data (e.g., single average)
    - But the user wants detailed breakdown (e.g., by subcounty, by facility, monthly trend)

    Args:
        original_query: The SQL query from the chart (usually returns an aggregate)
        user_intent: What the user wants, e.g.:
            - "group by subcounty" or "by subcounty"
            - "group by facility" or "facility level"
            - "monthly trend" or "over time"
            - "by level of care"

    Returns:
        A formatted string with:
        - Success: Complete data results ready for analysis/reporting
        - Failure: Clear error message after 3 attempts

    Example Usage:
        Input: original_query="SELECT AVG(score)...", user_intent="by subcounty"
        Output: Complete table with subcounty-level data
    """
    print(f"--- Calling restructure_chart_query_tool ---")
    print(f"User intent: {user_intent}")
    print(f"Original query length: {len(original_query)} chars")

    MAX_ATTEMPTS = 3
    attempt = 0
    conversation_history = []

    try:
        # Analyze the query structure
        components = _extract_query_components(original_query)
        print(f"Query analysis: {components}")

        while attempt < MAX_ATTEMPTS:
            attempt += 1
            print(f"\n=== ATTEMPT {attempt}/{MAX_ATTEMPTS} ===")

            # Build the restructuring prompt
            if attempt == 1:
                # First attempt - initial restructuring
                restructure_prompt = f"""You are a SQL query expert. Your task is to modify a SQL query to match the user's intent.

                ORIGINAL QUERY:
                ```sql
                {original_query}
                ```

                QUERY ANALYSIS:
                - Has CTEs (WITH clause): {components['has_with_clause']}
                - Has GROUP BY: {components['has_group_by']}
                - Has aggregations: {components['has_aggregations']}
                - Main table: {components['main_table']}

                USER'S INTENT: {user_intent}

                INSTRUCTIONS:
                1. Analyze the user's intent to determine what dimension they want to group by:
                - "by subcounty" / "subcounty" → GROUP BY Sub_County
                - "monthly" / "over time" / "trend" → GROUP BY month_name or Date
                - "by facility" / "facility level" → GROUP BY Facility_Name or similar
                - "by level" / "level of care" → GROUP BY hf_level or Level_of_care
                - "by owner" / "ownership" → GROUP BY hf_owner or Managing_authority

               ⚠️ CRITICAL REMINDER - TABLE SELECTION:
                **ALWAYS SELECT FROM phc_imputed_scores_1 IN YOUR FINAL SELECT STATEMENT**
                - The main data table is phc_imputed_scores_1 - this is mandatory
                - Do NOT use geojson_features_output or other tables in the main SELECT
                - CTEs are fine, but final SELECT must be FROM phc_imputed_scores_1
                

                2. If the query already has aggregations (AVG, SUM, etc.), keep them but add the GROUP BY.

                3. Add the grouping dimension to the SELECT clause if it's not already there.

                4. Remove any existing LIMIT clause or change it to LIMIT 1000 to get more data.

                5. Add ORDER BY to sort results meaningfully (usually by the aggregated metric DESC).

                6. CRITICAL: If the query has CTEs (WITH clauses), modify only the final SELECT statement, not the CTEs.

                7. Preserve all WHERE conditions, filters, and the original calculation logic.

                8. Return ONLY the modified SQL query, nothing else. No explanations, no markdown, just the SQL.

                MODIFIED QUERY:"""
            else:
                # Subsequent attempts - fix based on error
                last_error = conversation_history[-1]["error"]
                last_query = conversation_history[-1]["query"]

                restructure_prompt = f"""The previous query had an error. Please fix it.

                PREVIOUS QUERY ATTEMPT:
                ```sql
                {last_query}
                ```

                ERROR ENCOUNTERED:
                Type: {last_error['error_type']}
                Message: {last_error['error_message']}

                ⚠️ CRITICAL REMINDER - TABLE SELECTION:
                **ALWAYS SELECT FROM phc_imputed_scores_1 IN YOUR FINAL SELECT STATEMENT**
                - The main data table is phc_imputed_scores_1 - this is mandatory
                - Do NOT use geojson_features_output or other tables in the main SELECT
                - CTEs are fine, but final SELECT must be FROM phc_imputed_scores_1

                INSTRUCTIONS TO FIX:
                1. Read the error message carefully
                2. If it says "UNKNOWN_IDENTIFIER" or "Unknown column", check:
                - Are you using column names that don't exist?
                - Look at the original query to see actual column names
                3. If it says "UNKNOWN_TABLE", make sure you're using tables from the original query
                4. If it's a syntax error, check for:
                - Missing commas
                - Unclosed parentheses
                - Invalid SQL keywords
                5. Return ONLY the corrected SQL query, no explanations

                ORIGINAL QUERY FOR REFERENCE:
                ```sql
                {original_query}
                ```

                CORRECTED QUERY:"""

            # Call the LLM
            messages = [
                SystemMessage(
                    content="You are a SQL expert. Output only valid SQL code with no explanations or markdown."
                ),
                HumanMessage(content=restructure_prompt),
            ]

            response = get_llm().invoke(messages)
            modified_query = response.content.strip()

            # Clean up the response (remove markdown code blocks if present)
            modified_query = re.sub(
                r"^```sql\s*", "", modified_query, flags=re.IGNORECASE
            )
            modified_query = re.sub(r"^```\s*", "", modified_query, flags=re.IGNORECASE)
            modified_query = re.sub(r"\s*```", "", modified_query)
            modified_query = modified_query.strip()

            print(f"Generated query preview: {modified_query[:300]}...")

            # Validate that we got a query back
            if not modified_query or len(modified_query) < 20:
                print(f"❌ Query too short, trying again...")
                conversation_history.append(
                    {
                        "query": modified_query,
                        "error": {
                            "error_type": "Invalid output",
                            "error_message": "Generated query was too short or empty",
                        },
                    }
                )
                continue

            # Basic validation - check for SQL keywords
            if not re.search(
                r"\bSELECT\b.*\bFROM\b", modified_query, re.IGNORECASE | re.DOTALL
            ):
                print(f"❌ Not valid SQL, trying again...")
                conversation_history.append(
                    {
                        "query": modified_query,
                        "error": {
                            "error_type": "Invalid SQL",
                            "error_message": "Query doesn't contain required SELECT...FROM structure",
                        },
                    }
                )
                continue

            # EXECUTE QUERY - Get the actual data!
            print(f"🔍 Executing query against database...")
            execution_result = _test_query_execution(modified_query)

            if execution_result["success"]:
                # SUCCESS! Query works and we have data
                row_count = execution_result.get("row_count", 0)
                columns = execution_result.get("columns", [])
                data = execution_result.get("data", [])

                print(f"✅ Query executed successfully! Got {row_count} rows")

                # Format the response like other data tools
                formatted_data = {
                    "status": "success",
                    "source": "restructured_chart_query",
                    "row_count": row_count,
                    "columns": columns,
                    "data": data,
                    "attempts": attempt,
                    "query_used": modified_query,
                }

                # Create human-readable summary
                summary_lines = [
                    f"Restructured Query Results:",
                    f"- Source: Chart query restructured based on '{user_intent}'",
                    f"- Successfully executed after {attempt} attempt(s)",
                    f"- Found {row_count} rows with columns: {', '.join(columns)}",
                    "",
                ]

                # Add sample of the data
                sample_size = min(5, len(data))
                if sample_size > 0:
                    summary_lines.append("Sample data:")
                    for i in range(sample_size):
                        row = data[i]
                        row_desc = ", ".join(
                            [f"{col}: {row.get(col, 'N/A')}" for col in columns[:3]]
                        )
                        summary_lines.append(f"  Row {i+1}: {row_desc}")

                    if len(data) > sample_size:
                        summary_lines.append(
                            f"  ... and {len(data) - sample_size} more rows"
                        )

                summary_lines.append("")
                summary_lines.append("Full data:")
                summary_lines.append(json.dumps(formatted_data, indent=2, default=str))

                return "\n".join(summary_lines)
            else:
                # Query failed, record error and try again
                print(f"❌ Query failed: {execution_result['error_type']}")
                print(f"   Error: {execution_result['error_message'][:200]}...")

                conversation_history.append(
                    {"query": modified_query, "error": execution_result}
                )

                if attempt >= MAX_ATTEMPTS:
                    # Out of attempts
                    print(f"💥 Max attempts ({MAX_ATTEMPTS}) reached")
                    break

                # Continue to next attempt
                continue

        # If we get here, all attempts failed
        last_error = conversation_history[-1]["error"] if conversation_history else {}

        error_response = {
            "status": "error",
            "message": f"Failed to restructure and execute query after {MAX_ATTEMPTS} attempts",
            "last_error_type": last_error.get("error_type", "Unknown"),
            "last_error_message": last_error.get("error_message", "Unknown error"),
            "suggestion": "The chart's query may be too complex to restructure. Try using database_schema_advisor_tool to generate a fresh query instead.",
            "attempts": attempt,
        }

        return f"Error: {error_response['message']}\n\nDetails:\n{json.dumps(error_response, indent=2)}"

    except Exception as e:
        error_msg = str(e)
        print(f"❌ Critical error in restructure_chart_query_tool: {error_msg}")
        return f"Error: Critical error during query restructuring - {error_msg}\n\nSuggestion: Try using database_schema_advisor_tool to generate a fresh query instead."


@tool
def list_superset_dashboards_tool() -> str:
    """
    Use this tool to get processed charts and data from Superset.
    FIRST to see all available Superset dashboards.
    Always check all the charts in a dashboard first before deciding if or not you can answer the query.
    This helps you decide which dashboard_id to use with the 'find_charts_in_dashboard_tool'.
    Takes no arguments.
    """
    print("--- Calling list_superset_dashboards_tool ---")
    token = _get_superset_token()

    dashboards = _get_all_dashboards(token)
    if not dashboards:
        return "Error: Could not find any dashboards."

    formatted_list = "\n".join(
        [f"- Name: {d['name']}, ID: {d['id']}" for d in dashboards]
    )
    return f"The following dashboards are available:\n{formatted_list}"


@tool
def find_charts_in_dashboard_tool(dashboard_id: int, query: str) -> str:
    """
    Use this tool AFTER 'list_superset_dashboards_tool' to find charts within a specific dashboard.
    You MUST provide the `dashboard_id` and a `query` string to search for chart names.
    """
    print(
        f"--- Calling find_charts_in_dashboard_tool for dashboard_id: {dashboard_id} with query: '{query}' ---"
    )
    token = _get_superset_token()

    all_charts = _get_charts_in_dashboard(dashboard_id, token)

    if not all_charts:
        return f"Error: Could not retrieve any charts from dashboard ID {dashboard_id}."

    matching_charts = [
        chart for chart in all_charts if query.lower() in chart.get("name", "").lower()
    ]
    if not matching_charts:
        return f"I couldn't find any charts matching '{query}' in dashboard ID {dashboard_id}."

    formatted_list = "\n".join(
        [f"- Name: {c['name']}, ID: {c['id']}" for c in matching_charts]
    )
    return f"Found the following charts in dashboard {dashboard_id}:\n{formatted_list}"


@tool
def superset_reader_tool(chart_id: int) -> str:
    """
    Use this tool AFTER using 'find_charts_in_dashboard_tool' to get the actual data from a specific chart.
    Provide the integer 'chart_id' of the chart you want to read.

    CRITICAL - AFTER RECEIVING DATA:
    If the user wants a report or analysis, you MUST format your response to include a structured report block.
    Analyze the data and prepare a report in this EXACT format:

    [REPORT_START]
    title: Your Clear Descriptive Title Here
    summary: Your 2-3 sentence analysis with key findings, trends, and insights. Be specific with numbers and context.
    chart_type: line|bar|pie
    data: {"columns": ["Column1", "Column2"], "rows": [["value1", "value2"], ["value3", "value4"]]}
    [REPORT_END]

    Chart type selection guide:
    - line: Use for trends over time, showing changes/progression
    - bar: Use for comparing values across different categories
    - pie: Use for showing proportions/percentages that sum to a whole

    Data preparation:
    - Filter to the most relevant 10-15 rows
    - Ensure data is clean (no nulls, proper formatting)
    - For line charts: ensure chronological order
    - For pie charts: ensure values sum to meaningful total

    After the [REPORT_END] tag, provide a conversational summary for the user.
    """
    print(f"--- Calling superset_reader_tool for chart_id: {chart_id} ---")
    token = _get_superset_token()

    chart_data = _get_chart_data(chart_id, token)
    
    # Also return chart URL for frontend display
    superset_url = f"{SUPERSET_BASE_URL}/superset/dashboard/{chart_id}/"
    return f"{chart_data}\n\n[CHART_URL:{superset_url}]"


# Enhanced clickhouse_tool to return structured data for frontend
@tool
def clickhouse_tool(sql_query: str) -> str:
    """
    Executes a SQL query against the database.

    CRITICAL SAFETY RULE: You MUST NOT generate the SQL for this tool yourself.
    You are REQUIRED to first call the `database_schema_advisor_tool`.
    You MUST use the EXACT, unmodified SQL query provided in the advisor's response.
    DO NOT change, modify, or add to the query. Execute it exactly as given.
    """
    print(f"--- Executing ClickHouse query directly ---")

    try:
        client = _get_clickhouse_client()

        result = client.query(sql_query)

        if result.result_rows:
            columns = result.column_names
            rows = result.result_rows
            
            # Format for frontend table display
            table_data = [dict(zip(columns, row)) for row in rows[:50]]  # Limit to 50 rows for display
            
            formatted_data = {
                "status": "success",
                "row_count": len(rows),
                "columns": columns,
                "data": table_data,
            }
            
            # Return with TABLE marker for frontend parsing
            return f"{json.dumps(formatted_data, indent=2, default=str)}\n\n[TABLE_DATA:{json.dumps(table_data[:20])}]"
        else:
            return json.dumps(
                {
                    "status": "success",
                    "row_count": 0,
                    "message": "Query executed successfully but returned no rows.",
                }
            )

    except Exception as e:
        error_msg = str(e)
        print(f"❌ ClickHouse query failed: {error_msg}")

        suggestion = "An unknown database error occurred. Check your SQL syntax."

        if "UNKNOWN_TABLE" in error_msg or "UNKNOWN_IDENTIFIER" in error_msg:
            suggestion = (
                "CRITICAL FAILURE: The query failed because it uses a table or column name that does not exist. "
                "This almost certainly means you have ignored the `database_schema_advisor_tool` and invented your own SQL. "
                "DO NOT try to 'fix' this query by guessing new column names. "
                "Try the 'database_schema_advisor_tool' again,if you tried it more than twice switch to the dashboard tools "
            )

        return json.dumps(
            {
                "status": "error",
                "error": error_msg,
                "suggestion": suggestion,
            }
        )


@tool
def database_schema_advisor_tool(user_question: str) -> str:
    """
    Use this tool BEFORE writing any ClickHouse queries.
    It analyzes the user's question, finds the correct table and most relevant columns,
    and constructs a ready-to-use, validated SQL query template.

    This tool is REQUIRED before calling clickhouse_tool.
    """
    print(f"--- Analyzing database schema for: '{user_question}' ---")

    try:
        db_map = DatabaseMapBuilder.load_map("app/database_semantic_map.json")
    except FileNotFoundError:
        return (
            "Error: Database semantic map not found. "
            "Please ensure the map has been generated first."
        )

    question_embedding = get_model().encode([user_question])[0]

    # --- Step 1: Find the most relevant table ---
    table_scores = {
        key.replace("table_", ""): cosine_similarity([question_embedding], [embedding])[
            0
        ][0]
        for key, embedding in db_map.embeddings.items()
        if key.startswith("table_")
    }
    table_name = max(table_scores, key=table_scores.get)
    table_meta = db_map.tables[table_name]

    # --- Step 2: Find the most relevant columns for the query ---
    all_table_columns = db_map.columns.get(table_name, [])
    if not all_table_columns:
        return f"Error: No column metadata found for table '{table_name}'."

    column_scores = {}
    for col_meta in all_table_columns:
        # Create an embedding for the column description to match against the query
        col_embedding = get_model().encode([col_meta.description])[0]
        similarity = cosine_similarity([question_embedding], [col_embedding])[0][0]
        column_scores[col_meta.column_name] = similarity

    # Get top 2 most relevant columns that are used in aggregations
    relevant_agg_cols = [
        col.column_name for col in all_table_columns if col.used_in_aggregations
    ]

    # Filter scores to only include aggregatable columns and get the top 2
    top_columns = sorted(
        [
            (name, score)
            for name, score in column_scores.items()
            if name in relevant_agg_cols
        ],
        key=lambda x: x[1],
        reverse=True,
    )[:2]

    if not top_columns:
        return f"Error: Could not find any relevant metric columns for '{user_question}' in table '{table_name}'."

    # --- Step 3: Dynamically construct the aggregation part of the query ---
    column_names_to_agg = [col[0] for col in top_columns]

    if len(column_names_to_agg) > 1:
        # Create a composite score if multiple relevant columns are found
        aggregation_logic = f"ROUND(AVG(({' + '.join(column_names_to_agg)}) / {len(column_names_to_agg)}), 2)"
    else:
        # Average a single column if only one is found
        aggregation_logic = f"ROUND(AVG({column_names_to_agg[0]}), 2)"

    # --- Step 4: Detect filters from the user's question ---
    # (This logic is the same as before, no changes needed here)
    detected_filters = []
    question_lower = user_question.lower()
    if "nakuru" in question_lower:
        detected_filters.append("County = 'Nakuru County'")  # Use full county name
    if "trans nzoia" in question_lower or "transnzoia" in question_lower:
        detected_filters.append("County = 'Trans Nzoia County'")

    where_clause = f"WHERE {' AND '.join(detected_filters)}" if detected_filters else ""

    # --- Step 5: Build the final, reliable SQL template ---
    template_sql = f"""
SELECT
  Sub_County,
  {aggregation_logic} AS Avg_Score
FROM {table_name}
{where_clause}
GROUP BY Sub_County
ORDER BY Avg_Score DESC
""".strip()

    # --- Step 6: Build the comprehensive guidance response ---
    guidance = [
        "=" * 70,
        "🎯 READY-TO-USE SQL QUERY",
        "=" * 70,
        "",
        f"**Table to use:** {table_name}",
        f"**Purpose:** {table_meta.primary_use}",
        "",
        "**Dynamically identified relevant columns for aggregation:**",
        "\n".join([f"- `{col}`" for col in column_names_to_agg]),
        "",
        "**📝 Executable SQL Template:**",
        "```sql",
        template_sql,
        "```",
        "",
        "**💡 What to do next:**",
        "1. This query is ready to be executed.",
        "2. Copy the SQL and call `clickhouse_tool` with it.",
        "",
        "=" * 70,
    ]
    return "\n".join(guidance)


# @tool
# def chat_history_tool(session_id: str, search_term: str = None) -> str:
#     """
#     Use this tool to look up previous messages in the current conversation for context.
#     Provide the current 'session_id'. The LLM can then process the history.
#     Example: session_id='123e4567-e89b-12d3-a456-426614174000'
#     """
#     print(f"--- Calling ChatHistoryTool for session '{session_id}' ---")
#     try:
#         session_uuid = UUID(session_id)

#         with WhatsAppBotService() as service:
#             history = service.messages.get_conversation_history(session_uuid, limit=20)

#             if not history:
#                 return "No chat history found for this session."

#             # Format the history for the LLM
#             formatted_history = "\n".join(
#                 [
#                     f"{msg.direction.value.capitalize()}: {msg.text_content}"
#                     for msg in history
#                     if msg.text_content
#                 ]
#             )
#             return f"Chat history retrieved:\n{formatted_history}"

#     except Exception as e:
#         return f"Error retrieving chat history: {e}"


@tool
async def create_alert_tool(
    name: str,
    metric: str,
    condition: str,
    value: float,
    user_id: str,
    filters: Optional[Dict[str, Any]] = None,
) -> str:
    """
    Use this tool to create an alert or reminder for a user based on a specific data condition.

    Arguments:
    - name: A short name for the alert, derived from the user's request.
    - metric: The specific data point to monitor (e.g., 'ANC visits').
    - condition: The comparison to perform (e.g., 'less_than', 'greater_than').
    - value: The threshold value for the condition.
    - user_id: The unique ID of the user setting the alert. THIS IS REQUIRED.
    - filters: (Optional) A dictionary of filters to apply (e.g., {'county': 'Turkana'}).

    Example (with filter): "Alert me when ANC visits in Turkana drop below 60%"
    - name: "ANC visits alert for Turkana"
    - metric: "ANC visits"
    - condition: "less_than"
    - value: 60.0
    - user_id: "the-user-uuid"
    - filters: {"county": "Turkana"}

    Example (no filter): "Alert me when ANC visits drop below 60%"
    - name: "ANC visits alert"
    - metric: "ANC visits"
    - condition: "less_than"
    - value: 60.0
    - user_id: "the-user-uuid"
    """
    print(f"--- Calling CreateAlertTool for user '{user_id}' with name '{name}' ---")

    try:
        # Validate user_id format
        try:
            user_uuid = UUID(user_id)
        except ValueError as e:
            return f"Error: Invalid user ID format: {user_id}. {str(e)}"

        # Validate required parameters
        if not name or not metric or not condition:
            return "Error: Missing required parameters. Name, metric, and condition are required."

        # Validate condition values
        valid_conditions = ["less_than", "greater_than", "equals", "not_equals"]
        if condition not in valid_conditions:
            return f"Error: Invalid condition '{condition}'. Must be one of: {', '.join(valid_conditions)}"

        # Validate value
        try:
            value = float(value)
        except (ValueError, TypeError):
            return f"Error: Invalid value '{value}'. Must be a number."

        final_filters = filters or {}

        async with WhatsAppBotService() as service:
            print(f"--- Creating alert with filters: {final_filters} ---")

            # Create the alert configuration
            alert_config = await service.alerts.create_alert_from_config(
                user_id=user_uuid,
                name=name,
                metric=metric,
                condition=condition,
                value=value,
                filters=final_filters,
            )

            print(f"--- Alert created successfully with ID: {alert_config.id} ---")

            filter_text = ""
            if final_filters:
                filter_parts = [f"{k}: {v}" for k, v in final_filters.items()]
                filter_text = f" (with filters: {', '.join(filter_parts)})"

            return (
                f"✅ Alert '{name}' created successfully! "
                f"I'll notify you when {metric} {condition.replace('_', ' ')} {value}{filter_text}."
            )

    except Exception as e:
        error_msg = str(e)
        print(f"--- ERROR in CreateAlertTool: {error_msg} ---")

        if (
            "duplicate key" in error_msg.lower()
            or "unique constraint" in error_msg.lower()
        ):
            return f"Error: An alert with the name '{name}' already exists. Please choose a different name."
        elif "foreign key" in error_msg.lower():
            return f"Error: Invalid user ID or reference. Please try again."
        elif "connection" in error_msg.lower() or "database" in error_msg.lower():
            return "Error: Database connection issue. Please try again in a moment."
        else:
            return f"Sorry, I couldn't create the alert due to an unexpected error: {error_msg}"


class ReportInputs(BaseModel):
    """Input for generating a pdf report for a user"""

    report_data_json: str = Field(
        description=(
            "A JSON string containing the report definition. Must include:\n"
            "- title: str, report title\n"
            "- summary: str, summary text\n"
            "- table: { columns: [..], rows: [[..], ..] }\n"
            "- chart: { type: 'line'|'bar'|'pie', data: [...] }\n\n"
            "Example:\n"
            "{\n"
            '  "title": "Report Title Here",\n'
            '  "summary": "A detailed summary of the findings...",\n'
            '  "table": {\n'
            '    "columns": ["Column1", "Column2", "Column3"],\n'
            '    "rows": [["Value1", "Value2", "Value3"], ["Value4", "Value5", "Value6"]]\n'
            "  },\n"
            '  "chart": {\n'
            '    "type": "line",\n'
            '    "x": "ColumnName",\n'
            '    "y": "ValueColumn",\n'
            '    "data": [\n'
            '      {"ColumnName": "Label1", "ValueColumn": 100},\n'
            '      {"ColumnName": "Label2", "ValueColumn": 150}\n'
            "    ]\n"
            "  }\n"
            "}"
        )
    )

    whatsapp_number: str = Field(description="The WhatsApp number of the user.")
    image_path: Optional[str] = Field(
        default=None,
        description="Optional file path to an image (e.g., a map screenshot) to be embedded in the PDF.",
    )


@tool(args_schema=ReportInputs)
def generate_and_send_pdf_report(
    report_data_json: str,
    whatsapp_number: str,
) -> str:
    """
    Generate a branded PDF report with table, chart, and summary.

    LEGACY TOOL - Prefer using the [REPORT_START]...[REPORT_END] format instead.

    This tool is kept for backward compatibility but the preferred method is to
    format your response with the report structure, which triggers automatic PDF generation.

    Only use this tool if explicitly asked to manually generate a PDF.

    IMPORTANT: The report_data_json MUST be a valid JSON string with this exact structure:
    {
        "title": "Report Title Here",
        "summary": "A detailed summary of the findings...",
        "table": {
            "columns": ["Column1", "Column2", "Column3"],
            "rows": [
                ["Value1", "Value2", "Value3"],
                ["Value4", "Value5", "Value6"]
            ]
        },
        "chart": {
            "type": "line",  // Must be "line", "bar", or "pie"
            "x": "ColumnName",  // X-axis field
            "y": "ValueColumn",  // Y-axis field
            "data": [
                {"ColumnName": "Label1", "ValueColumn": 100},
                {"ColumnName": "Label2", "ValueColumn": 150}
            ]
        }
    }

    Args:
        report_data_json: JSON string containing title, summary, table, and chart data
        whatsapp_number: User's WhatsApp number (used in filename)
        output_directory: Directory where PDF will be saved (default: /app/generated_pdfs)

    Returns:
        Success message with file path, or error message if generation fails

    Example usage by LLM:
        When user asks for a PDF report, prepare the data in the correct JSON format,
        then call this tool with the JSON string and user's WhatsApp number.
    """
    print(f"--- Calling generate_pdf_report_tool for WhatsApp: {whatsapp_number} ---")

    # Validate WhatsApp number
    if not whatsapp_number or not whatsapp_number.strip():
        return "Error: WhatsApp number is required for PDF generation."

    # Validate and generate PDF
    success, result = validate_and_generate_pdf(
        json_data=report_data_json,
        whatsapp_number=whatsapp_number,
    )

    if success:
        print(f"--- PDF generated successfully: {result} ---")
        send_whatsapp_document(
            to_number=whatsapp_number,
            file_path=result,
            access_token=ACCESS_TOKEN,
            phone_number_id=ID,
            doc_name=result,
        )
        return (
            f"✅ PDF report generated successfully and sent succesfully!\n\n"
            f"Send a summary of the data to the user to accompany the pdf"
            f"The data to be summarized is : {report_data_json}"
        )
    else:
        print(f"--- PDF generation failed: {result} ---")
        return f"❌ Failed to generate PDF: {result}"


@tool
def phc_info_tool(query: str) -> str:
    """
    Use this tool when the user asks about the history or goals or info about PHC.
    It searches across the two reference PDFs using semantic embeddings.

    Args:
        query: The user's question (string).

    Returns:
        The most relevant excerpts from the PHC PDFs.
    """
    q_embedding = get_model().encode([query], convert_to_numpy=True)[0]

    similarities = cosine_similarity([q_embedding], all_chunks)[0]
    top_indices = similarities.argsort()[-3:][::-1]  # top 3 matches

    results = []
    for idx in top_indices:
        results.append(
            f"[{doc_map[idx]['doc'].upper()}]\n{doc_map[idx]['text'].strip()}\n"
        )

    return "\n".join(results)


class UserProfileInput(BaseModel):
    """Input for updating user profile"""

    user_id: str = Field(description="The UUID of the user to update")
    name: Optional[str] = Field(default=None, description="User's full name")
    county: Optional[str] = Field(
        default=None, description="User's county (e.g., 'Nairobi', 'Turkana')"
    )
    email: Optional[str] = Field(default=None, description="User's email address")
    organization: Optional[str] = Field(
        default=None, description="User's organization name"
    )


@tool(args_schema=UserProfileInput)
async def update_user_profile_tool(
    user_id: str,
    name: Optional[str] = None,
    county: Optional[str] = None,
    email: Optional[str] = None,
    organization: Optional[str] = None,
) -> str:
    """Optimized profile update with detailed timing"""
    import time

    timings = {}

    total_start = time.time()
    print(f"--- Starting profile update for {user_id} ---")

    try:
        user_uuid = UUID(user_id)
    except ValueError as e:
        return f"Error: Invalid user ID: {str(e)}"

    if not any([name, county, email, organization]):
        return "Error: Provide at least one field to update."

    try:
        # Time connection setup
        connection_start = time.time()
        async with WhatsAppBotService() as service:
            connection_time = time.time() - connection_start
            timings["connection_setup"] = connection_time
            print(f"✓ Connection setup: {connection_time:.2f}s")

            update_data = {}
            updated_fields = []

            if name is not None:
                update_data["name"] = name.strip()

                updated_fields.append(f"name to '{name}'")

            if county is not None:
                update_data["county"] = county.strip()
                updated_fields.append(f"county to '{county}'")

            if email is not None:
                update_data["email"] = email.strip().lower()
                updated_fields.append(f"email to '{email}'")

            if organization is not None:
                update_data["organization"] = organization.strip()
                updated_fields.append(f"organization to '{organization}'")

            # Time the actual database operation
            db_start = time.time()
            await service.users.update_by_id(user_uuid, **update_data)
            db_time = time.time() - db_start
            timings["database_update"] = db_time
            print(f"✓ Database update: {db_time:.2f}s")

            fields_text = ", ".join(updated_fields)

            total_time = time.time() - total_start
            timings["total"] = total_time

            print(f"--- Profile updated in {total_time:.2f}s: {fields_text} ---")
            print(f"Detailed timings: {timings}")

            return f"✅ Updated your {fields_text}."

    except Exception as e:
        error_msg = str(e)
        total_time = time.time() - total_start
        print(f"--- ERROR after {total_time:.2f}s: {error_msg} ---")
        print(f"Timings so far: {timings}")

        if "duplicate" in error_msg.lower() or "unique" in error_msg.lower():
            if "email" in error_msg.lower():
                return "Error: This email is already in use."

        return f"Error updating profile: {error_msg}"


@tool
async def search_learned_mappings_tool(query: str, county: str) -> str:
    """
    UPDATED: Now returns database queries, restructured queries, or charts.
    Priority: database_query > restructured_query > chart
    """
    print(
        f"--- Calling search_learned_mappings_tool for query: '{query[:200]}' in county: '{county}' ---"
    )

    try:
        async with WhatsAppBotService() as service:
            similar_mappings = await service.query_mappings.find_similar_mappings(
                query, limit=1, user_county=county
            )

            if not similar_mappings:
                response = {
                    "status": "miss",
                    "message": "No learned mappings found. Proceeding with standard dashboard search.",
                }
                return json.dumps(response)

            top_mapping = similar_mappings[0]

            # Determine the best solution to return
            response = {
                "status": "hit",
                "message": f"Found a learned solution for '{query[:50]}'",
                "mapping": {
                    "mapping_id": str(top_mapping.id),
                    "chart_id": top_mapping.chart_id,
                    "chart_name": top_mapping.chart_name,
                    "dashboard_id": top_mapping.dashboard_id,
                    # Database query (highest priority)
                    "database_query": top_mapping.database_query,
                    "database_query_success": top_mapping.database_query_success,
                    # Restructured query (second priority)
                    "restructured_query": top_mapping.restructured_query,
                    "restructured_query_success": top_mapping.restructured_query_success,
                },
            }

            return json.dumps(response)

    except Exception as e:
        print(f"--- ERROR in search_learned_mappings_tool: {e} ---")
        error_response = {
            "status": "error",
            "message": f"An error occurred while searching: {str(e)}",
        }
        return json.dumps(error_response)


# @tool
# async def save_query_chart_mapping_tool(
#     user_id: str,
#     user_query: str,
#     dashboard_id: int,
#     chart_id: int,
#     chart_name: str,
#     county: str,
# ) -> str:
#     """
#     Use this tool to save a mapping between a user's query and the chart they confirmed.

#     This helps the system learn from user interactions.

#     Args:
#         user_id: The user's UUID
#         user_query: The original question the user asked
#         dashboard_id: The dashboard ID where the chart is located
#         chart_id: The chart ID that answered the user's question
#         chart_name: The name of the chart
#         county: The county the chart is for
#     """
#     print(f"--- Calling save_query_chart_mapping_tool ---")
#     print(f"Query: '{user_query}' → Chart: '{chart_name}' (ID: {chart_id})")

#     try:
#         user_uuid = UUID(user_id)

#         async with WhatsAppBotService() as service:
#             mapping = await service.query_mappings.save_mapping(
#                 user_id=user_uuid,
#                 user_query=user_query.lower().strip(),
#                 dashboard_id=dashboard_id,
#                 chart_id=chart_id,
#                 chart_name=chart_name,
#                 county=county,
#             )

#             print(f"--- Mapping saved successfully with ID: {mapping.id} ---")

#             return (
#                 f"✓ Learned mapping: '{user_query}' → '{chart_name}'. "
#                 "This will help answer similar questions faster in the future."
#             )

#     except Exception as e:
#         print(f"--- ERROR in save_query_chart_mapping_tool: {e} ---")
#         return f"Error saving mapping: {str(e)}"

SUBCOUNTY_GEOJSON_PATHS = {
    "nakuru": "nakuru.geojson",
    "trans nzoia": "transzoia.geojson",
}


@tool
def redraw_map_from_data_tool(
    chart_data_json: str, title: str, county_name: str
) -> str:
    """
    Draws a choropleth map for a specific county (Nakuru or Trans Nzoia) at the subcounty level.

    Args:
        chart_data_json: JSON string of the chart data.
            Supported formats:
              1. { "columns": ["Subcounty", "Value"], "rows": [["A", 10], ["B", 20]] }
              2. { "Subcounty": ["A", "B"], "Value": [10, 20] }
        title: The title for the map.
        county_name: The name of the county to draw. Must be 'Nakuru' or 'Trans Nzoia'.
    """
    print(f"--- Calling redraw_subcounty_map_tool for county: {county_name} ---")

    # --- 1. Validate Inputs ---
    if not county_name:
        return "Error: `county_name` is required to select the correct map."

    normalized_county = county_name.lower().strip().replace(" ", "")
    if "transnzoia" in normalized_county:
        county_key = "trans nzoia"
    elif "nakuru" in normalized_county:
        county_key = "nakuru"
    else:
        return f"Error: No map file available for '{county_name}'. Available maps: Nakuru, Trans Nzoia."

    geojson_path = SUBCOUNTY_GEOJSON_PATHS.get(county_key)
    if not geojson_path or not os.path.exists(geojson_path):
        return f"Error: Map file not found for {county_name} at path: {geojson_path}"

    try:
        # --- 2. Load and Prepare Data ---
        data = json.loads(chart_data_json)

        # Detect input format automatically
        if "columns" in data and "rows" in data:
            df = pd.DataFrame(data["rows"], columns=data["columns"])
        else:
            # Assume dictionary format { "Subcounty": [...], "Value": [...] }
            df = pd.DataFrame(data)

        # Identify location and value columns
        if len(df.columns) < 2:
            return "Error: Data must have at least two columns (location and value)."

        location_col = df.columns[0]
        value_col = df.columns[1]

        # --- 3. Clean Names ---
        df[location_col] = df[location_col].astype(str).str.strip().str.title()

        # --- 4. Trans Nzoia Normalization ---
        if county_key == "trans nzoia":
            name_map = {
                "Trans Nzoia East": "Cherangany",
                "Trans Nzoia West": "Kwanza",
                "Transzoia East": "Cherangany",
                "Transzoia West": "Kwanza",
                "Trans  Nzoia East": "Cherangany",
                "Trans  Nzoia West": "Kwanza",
            }
            df[location_col] = df[location_col].replace(name_map)

        # --- 5. Load GeoJSON ---
        geo_df = gpd.read_file(geojson_path)

        merge_on_column = "name"
        if merge_on_column not in geo_df.columns:
            return f"Error: GeoJSON file for {county_name} is missing the required '{merge_on_column}' property."

        geo_df[merge_on_column] = (
            geo_df[merge_on_column].astype(str).str.strip().str.title()
        )

        # --- 6. Merge Data ---
        merged_df = geo_df.merge(
            df, left_on=merge_on_column, right_on=location_col, how="left"
        )

        # --- 7. Plot the Map ---
        fig, ax = plt.subplots(1, 1, figsize=(12, 12))
        merged_df.plot(
            column=value_col,
            ax=ax,
            legend=True,
            cmap="RdYlGn",
            linewidth=0.8,
            edgecolor="0.8",
            missing_kwds={"color": "lightgrey", "label": "No Data"},
        )

        ax.set_title(title, fontdict={"fontsize": "16", "fontweight": "3"})
        ax.set_axis_off()

        # --- 8. Save and Return Path ---
        output_directory = "app/generated_maps"
        os.makedirs(output_directory, exist_ok=True)
        image_path = os.path.join(output_directory, f"map_{uuid.uuid4()}.png")

        plt.savefig(image_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

        print(f"--- Map image successfully generated at: {image_path} ---")
        return f"Successfully generated map image. Saved at: {image_path}"

    except Exception as e:
        return f"Error redrawing map for {county_name}: {e}. Check if data columns and GeoJSON structure are correct."


# Lazy initialization for dashboard context advisor
_dashboard_context_cache = None


def _get_dashboard_context():
    """Lazy load dashboard context and embeddings to avoid slow imports."""
    global _dashboard_context_cache
    if _dashboard_context_cache is None:
        DASHBOARD_CONTEXT_JSON = json.load(open("dashboard.json"))
        CHART_CHUNKS = []
        for page_name, page_data in DASHBOARD_CONTEXT_JSON[
            "PHC PERFORMANCE DASHBOARD CONTEXT GUIDE"
        ].items():
            for viz in page_data["Visualizations"]:
                chunk_text = (
                    f"Page: {page_name}. "
                    f"Chart Title: {viz['Title']}. "
                    f"Description: {viz['Description']}"
                )
                CHART_CHUNKS.append({"title": viz["Title"], "text": chunk_text})
        CHUNK_EMBEDDINGS = get_model().encode([chunk["text"] for chunk in CHART_CHUNKS])
        _dashboard_context_cache = (CHART_CHUNKS, CHUNK_EMBEDDINGS)
    return _dashboard_context_cache


@tool
def dashboard_context_advisor_tool(query: str) -> str:
    """
    Use this tool FIRST when a user's data request is unclear or doesn't match a known chart.
    It takes the user's natural language query and returns the most relevant chart titles from the dashboard documentation.
    This helps translate a general question into a specific chart name that can be used with other tools.
    """

    print(f"--- Calling dashboard context advisor with query: {query} ---")

    # Lazy load dashboard context
    CHART_CHUNKS, CHUNK_EMBEDDINGS = _get_dashboard_context()

    # Find the top 3 most relevant charts
    query_embedding = get_model().encode([query])[0]
    similarities = cosine_similarity([query_embedding], CHUNK_EMBEDDINGS)[0]
    top_indices = similarities.argsort()[-3:][::-1]

    # Format the results for the agent
    results = []
    for idx in top_indices:
        # We only return the title, as that's what the agent needs for the next step
        results.append(f"- {CHART_CHUNKS[idx]['title']}")

    if not results:
        return "No relevant charts found in the documentation."

    output = (
        "Based on the user's query, the following charts seem most relevant. Use these titles for your search:\n"
        + "\n".join(results)
    )
    print(output)
    return output


all_tools = [
    database_schema_advisor_tool,
    clickhouse_tool,
    list_superset_dashboards_tool,
    find_charts_in_dashboard_tool,
    superset_reader_tool,
    create_alert_tool,
    generate_and_send_pdf_report,
    phc_info_tool,
    update_user_profile_tool,
    search_learned_mappings_tool,
    redraw_map_from_data_tool,
    dashboard_context_advisor_tool,
    restructure_chart_query_tool,
    # save_query_chart_mapping_tool,
]



