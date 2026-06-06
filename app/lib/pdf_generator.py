"""
PDF Report Generator for Hecta Consulting
Generates branded PDF reports with tables, charts, and summaries.
"""

import os
import io
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional, Literal
from pydantic import BaseModel, Field, validator
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate,
    Table,
    TableStyle,
    Paragraph,
    Spacer,
    Image,
    PageBreak,
)
from reportlab.lib.enums import TA_CENTER, TA_LEFT


# ============================================================================
# PYDANTIC MODELS FOR VALIDATION
# ============================================================================


class TableData(BaseModel):
    """Validates table structure"""

    columns: List[str] = Field(..., min_items=1, description="Table column headers")
    rows: List[List[str]] = Field(..., min_items=1, description="Table data rows")

    @validator("rows", pre=True)
    def convert_row_items_to_string(cls, v):
        """Converts all items in each row to a string before standard validation."""
        if isinstance(v, list):
            return [[str(item) for item in row] for row in v]
        return v

    @validator("rows")
    def validate_rows_match_columns(cls, rows, values):
        """Ensure each row has same number of items as columns"""
        if "columns" in values:
            col_count = len(values["columns"])
            for i, row in enumerate(rows):
                if len(row) != col_count:
                    raise ValueError(
                        f"Row {i} has {len(row)} items but expected {col_count} to match columns"
                    )
        return rows


class ChartData(BaseModel):
    """Validates chart structure"""

    type: Literal["line", "bar", "pie"] = Field(..., description="Chart type")
    x: Optional[str] = Field(None, description="X-axis field name (not used for pie)")
    y: Optional[str] = Field(None, description="Y-axis field name (not used for pie)")
    data: List[Dict[str, Any]] = Field(
        ..., min_items=1, description="Chart data points"
    )

    @validator("data")
    def validate_chart_data(cls, data, values):
        """Normalize data points into {x, y} schema and validate y-values."""
        chart_type = values.get("type")
        x_field = values.get("x")
        y_field = values.get("y")
        normalized = []

        for i, point in enumerate(data):
            if chart_type in ("line", "bar"):
                if not x_field or not y_field:
                    raise ValueError("Line/Bar charts require 'x' and 'y' field names")
                if x_field not in point or y_field not in point:
                    raise ValueError(
                        f"Data point {i} must contain '{x_field}' and '{y_field}' fields"
                    )
                normalized.append({"x": point[x_field], "y": point[y_field]})
            elif chart_type == "pie":
                if "label" in point and "value" in point:
                    normalized.append({"x": point["label"], "y": point["value"]})
                elif "x" in point and "y" in point:
                    normalized.append({"x": point["x"], "y": point["y"]})
                else:
                    raise ValueError(
                        f"Pie data point {i} must contain (label, value) or (x, y)"
                    )

            try:
                float(normalized[-1]["y"])
            except (ValueError, TypeError):
                raise ValueError(
                    f"Data point {i} has non-numeric y value: {normalized[-1]['y']}"
                )

        return normalized


class PDFReportData(BaseModel):
    """Complete PDF report data validation"""

    title: str = Field(..., min_length=1, max_length=200)
    summary: str = Field(..., min_length=1)
    table: TableData
    chart: ChartData
    map_path: Optional[str] = None

    class Config:
        extra = "forbid"


# ============================================================================
# BRAND STYLING CONSTANTS
# ============================================================================

HECTA_ORANGE = colors.HexColor("#F39C12")
HECTA_DARK = colors.HexColor("#2C3E50")
HECTA_GRAY = colors.HexColor("#7F8C8D")
HECTA_LIGHT_GRAY = colors.HexColor("#ECF0F1")


# ============================================================================
# PDF GENERATOR CLASS
# ============================================================================


class HectaPDFGenerator:
    """Generates branded PDF reports for Hecta Consulting"""

    def __init__(self, output_dir: str = "app/generated_pdfs"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.logo_path = Path("app/static/hecta_logo.png")
        if not self.logo_path.exists():
            print(f"WARNING: Logo not found at {self.logo_path}")
            self.logo_path = None

    def _create_filename(self, title: str, whatsapp_number: str) -> str:
        """Generate filename with timestamp and sanitized title"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_title = "".join(c for c in title if c.isalnum() or c in " _-").replace(
            " ", "_"
        )[:50]
        return f"report_{timestamp}_{safe_title}_{whatsapp_number}.pdf"

    def _create_chart(self, chart_data: ChartData) -> str:
        """Generate chart using matplotlib and return temp file path"""
        fig, ax = plt.subplots(figsize=(8, 5))

        # Set Hecta brand colors
        chart_color = "#F39C12"

        x_values = [point["x"] for point in chart_data.data]
        y_values = [float(point["y"]) for point in chart_data.data]

        if chart_data.type == "line":
            ax.plot(
                x_values,
                y_values,
                marker="o",
                color=chart_color,
                linewidth=2,
                markersize=8,
            )
            ax.set_xlabel(chart_data.x or "X", fontsize=11, color="#2C3E50")
            ax.set_ylabel(chart_data.y or "Y", fontsize=11, color="#2C3E50")
            ax.grid(True, alpha=0.3)
            ax.set_ylim(bottom=0)
            # CHANGE: Rotate labels to prevent overlap
            plt.xticks(rotation=45, ha="right")

        elif chart_data.type == "bar":
            ax.bar(x_values, y_values, color=chart_color, alpha=0.8)
            ax.set_xlabel(chart_data.x or "X", fontsize=11, color="#2C3E50")
            ax.set_ylabel(chart_data.y or "Y", fontsize=11, color="#2C3E50")
            ax.grid(True, axis="y", alpha=0.3)
            ax.set_ylim(bottom=0)
            # CHANGE: Rotate labels to prevent overlap
            plt.xticks(rotation=45, ha="right")

        elif chart_data.type == "pie":
            colors_palette = ["#F39C12", "#E67E22", "#D35400", "#E74C3C", "#C0392B"]
            ax.pie(
                y_values,
                labels=x_values,
                autopct="%1.1f%%",
                startangle=90,
                colors=colors_palette[: len(y_values)],
            )
            ax.axis("equal")

        # Style improvements
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(colors="#2C3E50")

        # Adjust layout to make room for rotated labels
        plt.tight_layout()

        buf = io.BytesIO()
        plt.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        buf.seek(0)
        return buf

    def _create_header(self) -> List:
        """Create PDF header with logo."""
        if self.logo_path and self.logo_path.exists():
            logo = Image(str(self.logo_path), width=2 * inch, height=0.6 * inch)
            return [logo, Spacer(1, 0.3 * inch)]
        return []

    def _create_title(self, title: str) -> List:
        """Create styled title section."""
        styles = getSampleStyleSheet()
        title_style = ParagraphStyle(
            "CustomTitle",
            parent=styles["Heading1"],
            fontSize=20,
            textColor=HECTA_DARK,
            spaceAfter=12,
            alignment=TA_CENTER,
            fontName="Helvetica-Bold",
        )
        return [Paragraph(title, title_style), Spacer(1, 0.2 * inch)]

    def _create_summary(self, summary: str) -> List:
        """Create styled summary section."""
        styles = getSampleStyleSheet()
        summary_style = ParagraphStyle(
            "CustomSummary",
            parent=styles["Normal"],
            fontSize=11,
            textColor=HECTA_DARK,
            spaceAfter=12,
            alignment=TA_LEFT,
            leading=16,
        )
        heading_style = ParagraphStyle(
            "SummaryHeading",
            parent=styles["Heading2"],
            fontSize=14,
            textColor=HECTA_ORANGE,
            spaceAfter=8,
            fontName="Helvetica-Bold",
        )
        return [
            Paragraph("Summary", heading_style),
            Paragraph(summary, summary_style),
            Spacer(1, 0.3 * inch),
        ]

    def _create_table(self, table_data: TableData) -> List:
        """Create styled table."""
        styles = getSampleStyleSheet()
        heading_style = ParagraphStyle(
            "TableHeading",
            parent=styles["Heading2"],
            fontSize=14,
            textColor=HECTA_ORANGE,
            spaceAfter=8,
            fontName="Helvetica-Bold",
        )

        data = [table_data.columns] + table_data.rows
        table = Table(data, repeatRows=1)

        table_style = TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), HECTA_ORANGE),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("ALIGN", (0, 0), (-1, 0), "CENTER"),
                ("BOTTOMPADDING", (0, 0), (-1, 0), 12),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, HECTA_LIGHT_GRAY]),
                ("GRID", (0, 0), (-1, -1), 0.5, HECTA_GRAY),
                ("BOX", (0, 0), (-1, -1), 1, HECTA_DARK),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ]
        )
        table.setStyle(table_style)

        return [
            Paragraph("Data Table", heading_style),
            Spacer(1, 0.1 * inch),
            table,
            Spacer(1, 0.3 * inch),
        ]

    def _create_chart_section(self, chart_data: ChartData) -> List:
        """Create chart section."""
        styles = getSampleStyleSheet()
        heading_style = ParagraphStyle(
            "ChartHeading",
            parent=styles["Heading2"],
            fontSize=14,
            textColor=HECTA_ORANGE,
            spaceAfter=8,
            fontName="Helvetica-Bold",
        )
        chart_buf = self._create_chart(chart_data)
        return [
            Paragraph("Visualization", heading_style),
            Spacer(1, 0.1 * inch),
            Image(chart_buf, width=6 * inch, height=3.75 * inch),
            Spacer(1, 0.2 * inch),
        ]

    def _create_map_section(self, map_path: Optional[str]) -> List:
        """Create map section if a map_path is provided and the file exists."""
        if not map_path or not Path(map_path).exists():
            return []

        styles = getSampleStyleSheet()
        heading_style = ParagraphStyle(
            "MapHeading",
            parent=styles["Heading2"],
            fontSize=14,
            textColor=HECTA_ORANGE,
            spaceAfter=8,
            fontName="Helvetica-Bold",
        )
        return [
            Paragraph("Geospatial Map", heading_style),
            Spacer(1, 0.1 * inch),
            Image(map_path, width=6 * inch, height=4.5 * inch, hAlign="CENTER"),
            Spacer(1, 0.2 * inch),
        ]

    def generate_pdf(self, data: PDFReportData, whatsapp_number: str) -> str:
        """Generate complete PDF report and return the file path."""
        filename = self._create_filename(data.title, whatsapp_number)
        output_path = self.output_dir / filename

        doc = SimpleDocTemplate(
            str(output_path),
            pagesize=A4,
            rightMargin=0.75 * inch,
            leftMargin=0.75 * inch,
            topMargin=0.75 * inch,
            bottomMargin=0.75 * inch,
        )

        story = []
        story.extend(self._create_header())
        story.extend(self._create_title(data.title))
        story.extend(self._create_summary(data.summary))
        story.extend(self._create_table(data.table))
        story.extend(self._create_chart_section(data.chart))
        story.extend(self._create_map_section(data.map_path))

        styles = getSampleStyleSheet()
        footer_style = ParagraphStyle(
            "Footer",
            parent=styles["Normal"],
            fontSize=8,
            textColor=HECTA_GRAY,
            alignment=TA_CENTER,
        )
        story.append(Spacer(1, 0.5 * inch))
        story.append(
            Paragraph(
                f"Generated on {datetime.now().strftime('%B %d, %Y at %I:%M %p')} | Hecta Consulting",
                footer_style,
            )
        )

        doc.build(story)
        return str(output_path)


# ============================================================================
# HELPER FUNCTION FOR VALIDATION AND GENERATION
# ============================================================================


def validate_and_generate_pdf(
    json_data: str, whatsapp_number: str, output_dir: str = "app/generated_pdfs"
) -> tuple[bool, str]:
    """Validate JSON data and generate PDF, returning (success, message_or_path)."""
    import json

    try:
        data_dict = json.loads(json_data)
        validated_data = PDFReportData(**data_dict)
        generator = HectaPDFGenerator(output_dir=output_dir)
        pdf_path = generator.generate_pdf(validated_data, whatsapp_number)
        return True, pdf_path
    except json.JSONDecodeError as e:
        return False, f"Invalid JSON format: {e}"
    except Exception as e:
        # Catches Pydantic validation errors and other exceptions
        return False, f"PDF generation failed: {e}"
