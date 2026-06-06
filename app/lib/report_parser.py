"""
Report data extraction from agent responses
"""

import re
import json
from typing import Optional, Dict, Any


def extract_report_data(agent_response: str) -> Optional[Dict[str, Any]]:
    """
    Extract structured report data from agent response.

    Args:
        agent_response: The full response text from the agent

    Returns:
        Dict with report data if found, None otherwise
    """
    # Look for [REPORT_START]...[REPORT_END] block
    pattern = r"\[REPORT_START\](.*?)\[REPORT_END\]"
    match = re.search(pattern, agent_response, re.DOTALL)

    if not match:
        return None

    report_block = match.group(1).strip()

    # Parse the structured data
    lines = report_block.split("\n")
    report_data = {}

    for line in lines:
        line = line.strip()
        if not line:
            continue

        if line.startswith("title:"):
            report_data["title"] = line[6:].strip()
        elif line.startswith("summary:"):
            report_data["summary"] = line[8:].strip()
        elif line.startswith("chart_type:"):
            chart_type = line[11:].strip().lower()
            if chart_type not in ["line", "bar", "pie"]:
                print(f"Invalid chart type: {chart_type}, defaulting to 'bar'")
                chart_type = "bar"
            report_data["chart_type"] = chart_type
        elif line.startswith("data:"):
            try:
                data_str = line[5:].strip()
                data_json = json.loads(data_str)

                # Validate data structure
                if "columns" not in data_json or "rows" not in data_json:
                    print("Data missing 'columns' or 'rows' keys")
                    return None

                if not isinstance(data_json["columns"], list) or not isinstance(
                    data_json["rows"], list
                ):
                    print("Data 'columns' and 'rows' must be lists")
                    return None

                report_data["data"] = data_json
            except json.JSONDecodeError as e:
                print(f"Error parsing data JSON: {e}")
                return None
        ## FIX: Added logic to parse the 'map_path' from the report block.
        elif line.startswith("map_path:"):
            report_data["map_path"] = line[9:].strip()

    # Validate required fields
    required_fields = ["title", "summary", "chart_type", "data"]
    missing = [f for f in required_fields if f not in report_data]

    if missing:
        print(f"Missing required fields in report: {missing}")
        return None

    return report_data


def clean_response_for_user(agent_response: str) -> str:
    """
    Remove the [REPORT_START]...[REPORT_END] block from agent response
    so user only sees the conversational part.

    Args:
        agent_response: The full response text from the agent

    Returns:
        Cleaned response without the report block
    """
    pattern = r"\[REPORT_START\].*?\[REPORT_END\]\s*"
    cleaned = re.sub(pattern, "", agent_response, flags=re.DOTALL)
    return cleaned.strip()


def parse_numeric_value(value: Any) -> float:
    """
    Parse various numeric formats into float values.

    Handles:
    - Percentages: "37%" -> 37.0
    - Plain numbers: "42" -> 42.0
    - Floats: "3.14" -> 3.14
    - Already numeric: 37 -> 37.0

    Args:
        value: The value to parse (can be string, int, float)

    Returns:
        Parsed float value

    Raises:
        ValueError: If value cannot be parsed as numeric
    """
    if isinstance(value, (int, float)):
        return float(value)

    if isinstance(value, str):
        # Remove whitespace
        value = value.strip()

        # Handle percentage
        if value.endswith("%"):
            return float(value[:-1])

        # Handle comma-separated numbers (e.g., "1,234.56")
        value = value.replace(",", "")

        # Try to convert to float
        return float(value)

    # Fallback for other types
    return float(value)


def capitalize_label(label: str) -> str:
    """
    Convert label to sentence case (first letter capitalized).

    Args:
        label: The label string to capitalize

    Returns:
        Label with first letter capitalized
    """
    if not isinstance(label, str) or not label:
        return str(label)

    # Convert to string and capitalize first letter
    label_str = str(label).strip()
    if label_str:
        return label_str[0].upper() + label_str[1:]
    return label_str


def prepare_pdf_data(report_data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Convert extracted report data into the format expected by PDF generator.

    Args:
        report_data: Extracted report data from agent response

    Returns:
        Data formatted for validate_and_generate_pdf
    """
    columns = report_data["data"]["columns"]
    rows = report_data["data"]["rows"]
    chart_type = report_data["chart_type"]
    map_path = report_data.get("map_path")  # Use .get() for safety

    # Capitalize column names
    columns = [capitalize_label(col) for col in columns]

    # Prepare chart data based on type
    chart_data = []

    if chart_type == "pie":
        # For pie charts, use first column as label, second as value
        for row in rows:
            label = capitalize_label(str(row[0]))
            value = parse_numeric_value(row[1]) if len(row) > 1 else 0
            chart_data.append({"label": label, "value": value})
    else:
        # For line/bar charts, use x and y structure
        x_field = columns[0]
        y_field = columns[1] if len(columns) > 1 else columns[0]

        for row in rows:
            point = {}
            for i, col in enumerate(columns):
                if i < len(row):
                    # For the first column (x-axis), capitalize if it's a string
                    if i == 0:
                        point[col] = capitalize_label(str(row[i]))
                    else:
                        # For other columns (y-axis), parse as numeric
                        try:
                            point[col] = parse_numeric_value(row[i])
                        except (ValueError, TypeError):
                            # If parsing fails, keep original value
                            point[col] = row[i]
            chart_data.append(point)

    # Capitalize table rows (first column only for labels)
    formatted_rows = []
    for row in rows:
        formatted_row = [capitalize_label(str(row[0]))] + list(row[1:])
        formatted_rows.append(formatted_row)

    # Build the complete PDF data structure
    pdf_data = {
        "title": report_data["title"],
        "summary": report_data["summary"],
        "table": {"columns": columns, "rows": formatted_rows},
        "chart": {
            "type": chart_type,
            "x": columns[0],
            "y": columns[1] if len(columns) > 1 else columns[0],
            "data": chart_data,
        },
        "map_path": map_path,
    }

    return pdf_data
