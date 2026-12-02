import os

import io

import tempfile

import streamlit as st

import pandas as pd

import numpy as np

import lasio

import plotly.graph_objects as go

from app.ml_agent import MLAgent

from plotly.subplots import make_subplots

from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
)

from sklearn.neural_network import MLPRegressor

from sklearn.impute import SimpleImputer

from sklearn.model_selection import train_test_split

from sklearn.pipeline import Pipeline

from sklearn.preprocessing import StandardScaler

from sklearn.metrics import (
    r2_score,
    mean_squared_error,
    mean_absolute_error,
)

import streamlit as st
from app.ml_agent import MLAgent
import app.ml_agent as ml_module

# Initialize ML Agent
ml_agent = MLAgent()

# Temporary diagnostic checks
st.write("ML module location:", ml_module.__file__)
st.write("ML class location:", MLAgent.__module__)

st.write(
    "Method exists in class:",
    hasattr(MLAgent, "diagnose_residuals")
)

st.write(
    "Method exists in instance:",
    hasattr(ml_agent, "diagnose_residuals")
)
from geoai_copilot.data import qc_summary

from geoai_copilot.ml import benchmark_regressors

from geoai_copilot.petrophysics import add_basic_petrophysics

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    PageBreak,
    Image,
)

def create_professional_pdf_report(
    output_path,
    report_title="GeoAI Copilot — Integrated Geoscience Analysis Report",
):
    """
    Generate a professional PDF report using the current
    GeoAI Copilot Streamlit session data.
    """

    doc = SimpleDocTemplate(
        output_path,
        pagesize=A4,
        rightMargin=45,
        leftMargin=45,
        topMargin=50,
        bottomMargin=45,
    )

    styles = getSampleStyleSheet()

        # -------------------------------------------------
    # PROFESSIONAL REPORT COLOR THEME
    # -------------------------------------------------

    primary_color = colors.HexColor("#0B3D5C")
    secondary_color = colors.HexColor("#1F77B4")
    accent_color = colors.HexColor("#2A9D8F")
    light_blue = colors.HexColor("#EAF8F7")
    light_teal = colors.HexColor("#E8F5F5")
    light_gray = colors.HexColor("#F4F6F8")
    dark_text = colors.HexColor("#24323D")

    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        alignment=TA_CENTER,
        fontSize=22,
        leading=27,
        textColor=primary_color,
        spaceAfter=18,
    )

    heading_style = ParagraphStyle(
        "ReportHeading",
        parent=styles["Heading1"],
        fontSize=15,
        leading=19,
        textColor=primary_color,
        spaceBefore=16,
        spaceAfter=9,
        borderPadding=4,
    )

    subheading_style = ParagraphStyle(
        "ReportSubHeading",
        parent=styles["Heading2"],
        fontSize=11,
        leading=14,
        textColor=secondary_color,
        spaceBefore=9,
        spaceAfter=6,
    )

    body_style = ParagraphStyle(
        "ReportBody",
        parent=styles["BodyText"],
        fontSize=9.5,
        leading=14,
        textColor=dark_text,
        spaceAfter=7,
    )

    small_style = ParagraphStyle(
        "ReportSmall",
        parent=styles["BodyText"],
        fontSize=8,
        leading=11,
        textColor=colors.grey,
    )

    story = []

        # -------------------------------------------------
    # PLOTLY PDF FIGURE STYLE
    # -------------------------------------------------

    def prepare_figure_for_pdf(figure):
        figure.update_layout(
            template="plotly_white",
            paper_bgcolor="white",
            plot_bgcolor="white",
            font=dict(
                color="#24323D"
            ),
        )

        figure.update_xaxes(
            showgrid=True,
            gridcolor="#D9E2F3",
            zeroline=False,
        )

        figure.update_yaxes(
            showgrid=True,
            gridcolor="#D9E2F3",
            zeroline=False,
        )

        return figure

    # -------------------------------------------------
    # TITLE PAGE
    # -------------------------------------------------

    story.append(Spacer(1, 1.2 * inch))

    story.append(
        Paragraph(
            report_title,
            title_style,
        )
    )

    story.append(
        Spacer(1, 0.25 * inch)
    )

    story.append(
        Paragraph(
            "Automated Integrated Analysis Report",
            ParagraphStyle(
                "Subtitle",
                parent=body_style,
                alignment=TA_CENTER,
                fontSize=12,
            ),
        )
    )

    story.append(
        Spacer(1, 0.5 * inch)
    )

    story.append(
        Paragraph(
            "Generated by GeoAI Copilot",
            ParagraphStyle(
                "GeneratedBy",
                parent=body_style,
                alignment=TA_CENTER,
                fontSize=10,
            ),
        )
    )

    story.append(
        Spacer(1, 0.15 * inch)
    )

    story.append(
        Paragraph(
            pd.Timestamp.now().strftime(
                "%d %B %Y"
            ),
            ParagraphStyle(
                "Date",
                parent=small_style,
                alignment=TA_CENTER,
            ),
        )
    )

    story.append(
        PageBreak()
    )

    # -------------------------------------------------
    # DATASET SUMMARY
    # -------------------------------------------------

    df_report = st.session_state.get(
        "df",
        None,
    )

    story.append(
        Paragraph(
            "1. Dataset Summary",
            heading_style,
        )
    )

    if df_report is not None:

        story.append(
            Paragraph(
                f"The current analysis dataset contains "
                f"<b>{len(df_report):,}</b> rows and "
                f"<b>{len(df_report.columns):,}</b> columns.",
                body_style,
            )
        )

        well_candidates = [
            "WELL",
            "Well",
            "well",
        ]

        well_column = next(
            (
                col
                for col in well_candidates
                if col in df_report.columns
            ),
            None,
        )

        if well_column is not None:

            well_values = (
                df_report[well_column]
                .dropna()
                .astype(str)
                .unique()
                .tolist()
            )

            story.append(
                Paragraph(
                    f"Number of identified wells: "
                    f"<b>{len(well_values)}</b>",
                    body_style,
                )
            )

        numeric_count = len(
            df_report.select_dtypes(
                include="number"
            ).columns
        )

        story.append(
            Paragraph(
                f"Numeric curves/parameters available: "
                f"<b>{numeric_count}</b>",
                body_style,
            )
        )

    else:

        story.append(
            Paragraph(
                "No active dataset was available at "
                "the time of report generation.",
                body_style,
            )
        )

    # -------------------------------------------------
    # DATA QUALITY
    # -------------------------------------------------

    story.append(
        Paragraph(
            "2. Data Quality",
            heading_style,
        )
    )

    if df_report is not None:

        total_cells = (
            df_report.shape[0]
            * df_report.shape[1]
        )

        missing_cells = int(
            df_report.isna().sum().sum()
        )

        completeness_value = (
            (
                1
                - (
                    missing_cells
                    / total_cells
                )
            )
            * 100
            if total_cells
            else 0
        )

        duplicate_count = int(
            df_report.duplicated().sum()
        )

        quality_data = [
            ["Parameter", "Result"],
            [
                "Completeness",
                f"{completeness_value:.2f}%",
            ],
            [
                "Missing cells",
                f"{missing_cells:,}",
            ],
            [
                "Duplicate rows",
                f"{duplicate_count:,}",
            ],
        ]

        quality_table = Table(
            quality_data,
            colWidths=[
                2.8 * inch,
                2.5 * inch,
            ],
        )

        quality_table.setStyle(
            TableStyle(
                [
                    (
                        "BACKGROUND",
                        (0, 0),
                        (-1, 0),
                        primary_color,
                    ),
                    (
                        "GRID",
                        (0, 0),
                        (-1, -1),
                        0.5,
                        colors.grey,
                    ),
                    (
                        "FONTNAME",
                        (0, 0),
                        (-1, 0),
                        "Helvetica-Bold",
                    ),
                    (
                        "VALIGN",
                        (0, 0),
                        (-1, -1),
                        "MIDDLE",
                    ),
                    (
                        "LEFTPADDING",
                        (0, 0),
                        (-1, -1),
                        6,
                    ),
                    (
                        "RIGHTPADDING",
                        (0, 0),
                        (-1, -1),
                        6,
                    ),
                ]
            )
        )

        story.append(
            quality_table
        )

        story.append(
            Spacer(1, 0.15 * inch)
        )

    # -------------------------------------------------
    # PETROPHYSICAL ANALYSIS
    # -------------------------------------------------

    story.append(
        Paragraph(
            "3. Petrophysical Analysis",
            heading_style,
        )
    )

    petro_df = st.session_state.get(
        "petrophysics_df",
        df_report,
    )

    if petro_df is not None:

        petro_parameters = [
            "VSH",
            "PHID",
            "PHIE",
            "SW",
            "SWE",
            "SO",
            "SH",
            "PERMEABILITY",
            "K",
        ]

        petro_rows = [
            [
                "Parameter",
                "Valid",
                "Minimum",
                "Maximum",
                "Mean",
            ]
        ]

        for parameter in petro_parameters:

            if parameter not in petro_df.columns:
                continue

            values = pd.to_numeric(
                petro_df[parameter],
                errors="coerce",
            )

            values = values.replace(
                [
                    np.inf,
                    -np.inf,
                ],
                np.nan,
            ).dropna()

            if values.empty:
                continue

            petro_rows.append(
                [
                    parameter,
                    f"{len(values):,}",
                    f"{values.min():.4f}",
                    f"{values.max():.4f}",
                    f"{values.mean():.4f}",
                ]
            )

        if len(petro_rows) > 1:

            petro_table = Table(
                petro_rows,
                colWidths=[
                    1.25 * inch,
                    1.0 * inch,
                    1.15 * inch,
                    1.15 * inch,
                    1.0 * inch,
                ],
            )

            petro_table.setStyle(
                TableStyle(
                    [
                        (
                            "BACKGROUND",
                            (0, 0),
                            (-1, 0),
                            primary_color,
                        ),
                        (
                            "GRID",
                            (0, 0),
                            (-1, -1),
                            0.5,
                            colors.grey,
                        ),
                        (
                            "FONTNAME",
                            (0, 0),
                            (-1, 0),
                            "Helvetica-Bold",
                        ),
                        (
                            "ALIGN",
                            (1, 1),
                            (-1, -1),
                            "RIGHT",
                        ),
                    ]
                )
            )

            story.append(
                petro_table
            )

        else:

            story.append(
                Paragraph(
                    "No calculated petrophysical parameters "
                    "were available.",
                    body_style,
                )
            )

                # -------------------------------------------------
    # PHIE VS DEPTH FIGURE
    # -------------------------------------------------

    phi_figure = st.session_state.get(
        "report_phi_figure",
        None,
    )

    if phi_figure is not None:

        story.append(
            Spacer(1, 0.15 * inch)
        )

        story.append(
            Paragraph(
                "Effective Porosity (PHIE) vs Depth",
                subheading_style,
            )
        )

        try:

            phi_figure = prepare_figure_for_pdf(
                phi_figure
            )
            phi_image_bytes = phi_figure.to_image(
                format="png",
                width=1200,
                height=800,
                scale=1.5,
            )

            phi_image = Image(
                io.BytesIO(phi_image_bytes),
                width=6.7 * inch,
                height=4.45 * inch,
            )

            story.append(
                phi_image
            )

            story.append(
                Spacer(1, 0.1 * inch)
            )

            story.append(
                Paragraph(
                    "Figure 1. Effective porosity (PHIE) "
                    "variation with depth based on the current "
                    "petrophysical analysis.",
                    small_style,
                )
            )

        except Exception as e:

            story.append(
                Paragraph(
                    "PHIE vs Depth figure could not be "
                    "embedded in the PDF.",
                    small_style,
                )
            )

    # -------------------------------------------------
    # WELL-LOG INTERPRETATION
    # -------------------------------------------------

    story.append(
        Paragraph(
            "4. Well-Log Interpretation",
            heading_style,
        )
    )

    detected_logs = st.session_state.get(
        "report_detected_logs",
        None,
    )

    if detected_logs:

        log_text = ", ".join(
            [
                f"{name} ({curve})"
                for name, curve
                in detected_logs.items()
            ]
        )

        story.append(
            Paragraph(
                "Recognized well-log curves include: "
                f"<b>{log_text}</b>.",
                body_style,
            )
        )

    else:

        story.append(
            Paragraph(
                "Well-log curve information was available "
                "through the current dataset.",
                body_style,
            )
        )

            # -------------------------------------------------
    # WELL-LOG VISUALIZATION FIGURE
    # -------------------------------------------------

    well_log_figure = st.session_state.get(
        "report_well_log_figure",
        None,
    )

    if well_log_figure is not None:

        story.append(
            Spacer(1, 0.15 * inch)
        )

        story.append(
            Paragraph(
                "Multi-Track Well-Log Visualization",
                subheading_style,
            )
        )

        try:

            well_log_figure = prepare_figure_for_pdf(
                well_log_figure
            )

            well_log_image_bytes = (
                well_log_figure.to_image(
                    format="png",
                    width=1400,
                    height=900,
                    scale=1.5,
                )
            )

            well_log_image = Image(
                io.BytesIO(
                    well_log_image_bytes
                ),
                width=6.7 * inch,
                height=4.3 * inch,
            )

            story.append(
                well_log_image
            )

            story.append(
                Spacer(1, 0.1 * inch)
            )

            story.append(
                Paragraph(
                    "Figure 2. Multi-track visualization of "
                    "the available well-log measurements.",
                    small_style,
                )
            )

        except Exception:

            story.append(
                Paragraph(
                    "The multi-track well-log figure "
                    "could not be embedded in the PDF.",
                    small_style,
                )
            )

    # -------------------------------------------------
    # AI / ML RESULTS
    # -------------------------------------------------

    story.append(
        Paragraph(
            "5. AI/ML Results",
            heading_style,
        )
    )

    ml_results_report = st.session_state.get(
        "ml_results",
        None,
    )

    if (
        ml_results_report is not None
        and not ml_results_report.empty
    ):

        model_column = None

        for col in ml_results_report.columns:

            if str(col).strip().lower() in [
                "model",
                "model_name",
                "algorithm",
            ]:

                model_column = col
                break

        metric_columns = [
            col
            for col in [
                "R²",
                "R2",
                "RMSE",
                "MAE",
            ]
            if col in ml_results_report.columns
        ]

        if (
            model_column is not None
            and metric_columns
        ):

            ml_rows = [
                [
                    "Model"
                ]
                + metric_columns
            ]

            for _, row in (
                ml_results_report.iterrows()
            ):

                ml_rows.append(
                    [
                        str(
                            row[model_column]
                        )
                    ]
                    + [
                        (
                            f"{float(row[col]):.4f}"
                            if pd.notna(row[col])
                            else "-"
                        )
                        for col in metric_columns
                    ]
                )

            ml_table = Table(
                ml_rows,
                repeatRows=1,
            )

            ml_table.setStyle(
                TableStyle(
                    [
                        (
                            "BACKGROUND",
                            (0, 0),
                            (-1, 0),
                            primary_color,
                        ),
                        (
                            "GRID",
                            (0, 0),
                            (-1, -1),
                            0.5,
                            colors.grey,
                        ),
                        (
                            "FONTNAME",
                            (0, 0),
                            (-1, 0),
                            "Helvetica-Bold",
                        ),
                        (
                            "ALIGN",
                            (1, 1),
                            (-1, -1),
                            "RIGHT",
                        ),
                    ]
                )
            )

            story.append(
                ml_table
            )

    else:

        story.append(
            Paragraph(
                "No AI/ML results were available "
                "for export.",
                body_style,
            )
        )

            # -------------------------------------------------
    # AI / ML MODEL PERFORMANCE FIGURE
    # -------------------------------------------------

    ml_performance_figure = st.session_state.get(
        "report_ml_performance_figure",
        None,
    )

    if ml_performance_figure is not None:

        story.append(
            Spacer(1, 0.2 * inch)
        )

        story.append(
            Paragraph(
                "AI/ML Model Performance Comparison",
                subheading_style,
            )
        )

        try:

            ml_performance_figure = prepare_figure_for_pdf(
                ml_performance_figure
            )
                        
            ml_performance_image_bytes = (
                ml_performance_figure.to_image(
                    format="png",
                    width=1400,
                    height=800,
                    scale=1.5,
                )
            )

            ml_performance_image = Image(
                io.BytesIO(
                    ml_performance_image_bytes
                ),
                width=6.7 * inch,
                height=3.8 * inch,
            )

            story.append(
                ml_performance_image
            )

            story.append(
                Spacer(1, 0.1 * inch)
            )

            story.append(
                Paragraph(
                    "Figure 3. Comparative performance of "
                    "the AI/ML models evaluated in the "
                    "current analysis.",
                    small_style,
                )
            )

        except Exception:

            story.append(
                Paragraph(
                    "The AI/ML model performance figure "
                    "could not be embedded in the PDF.",
                    small_style,
                )
            )

                # -------------------------------------------------
    # ACTUAL VS PREDICTED PHI FIGURE
    # -------------------------------------------------

    actual_predicted_figure = st.session_state.get(
        "report_actual_predicted_figure",
        None,
    )

    if actual_predicted_figure is not None:

        story.append(
            Spacer(1, 0.2 * inch)
        )

        story.append(
            Paragraph(
                "Actual vs Predicted PHI",
                subheading_style,
            )
        )

        try:

            actual_predicted_figure = (
                prepare_figure_for_pdf(
                    actual_predicted_figure
                )
            )

            actual_predicted_image_bytes = (
                actual_predicted_figure.to_image(
                    format="png",
                    width=1400,
                    height=850,
                    scale=1.5,
                )
            )

            actual_predicted_image = Image(
                io.BytesIO(
                    actual_predicted_image_bytes
                ),
                width=6.7 * inch,
                height=4.05 * inch,
            )

            story.append(
                actual_predicted_image
            )

            story.append(
                Spacer(1, 0.1 * inch)
            )

            story.append(
                Paragraph(
                    "Figure 4. Comparison between actual and "
                    "predicted PHI values for the selected "
                    "AI/ML model.",
                    small_style,
                )
            )

        except Exception:

            story.append(
                Paragraph(
                    "The actual versus predicted PHI figure "
                    "could not be embedded in the PDF.",
                    small_style,
                )
            )

    # -------------------------------------------------
    # CONCLUSIONS
    # -------------------------------------------------

    story.append(
        Paragraph(
            "6. Conclusions & Key Findings",
            heading_style,
        )
    )

    if df_report is not None:

        story.append(
            Paragraph(
                f"The analyzed dataset contains "
                f"<b>{len(df_report):,}</b> rows and "
                f"<b>{len(df_report.columns):,}</b> columns.",
                body_style,
            )
        )

    if petro_df is not None:

        if "PHIE" in petro_df.columns:

            phie_values = pd.to_numeric(
                petro_df["PHIE"],
                errors="coerce",
            ).replace(
                [
                    np.inf,
                    -np.inf,
                ],
                np.nan,
            ).dropna()

            if not phie_values.empty:

                story.append(
                    Paragraph(
                        f"Effective porosity (PHIE) has a "
                        f"mean value of "
                        f"<b>{phie_values.mean():.4f}</b>.",
                        body_style,
                    )
                )

    if (
        ml_results_report is not None
        and not ml_results_report.empty
    ):

        story.append(
            Paragraph(
                "AI/ML model results were generated from "
                "the current training, testing and "
                "preprocessing configuration.",
                body_style,
            )
        )

    story.append(
        Paragraph(
            "Automated findings should be reviewed by a "
            "qualified geoscientist before being used for "
            "final technical or operational decisions.",
            body_style,
        )
    )

    # -------------------------------------------------
    # BUILD PDF
    # -------------------------------------------------

    doc.build(story)

# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="GeoAI Copilot",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =========================================================
# CUSTOM STYLING
# =========================================================

st.markdown(
    """
    <style>
    .main {
        padding-top: 1rem;
    }

    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }

    .geoai-header {
        padding: 1.2rem 1.5rem;
        border-radius: 12px;
        margin-bottom: 1.5rem;
        border: 1px solid rgba(128, 128, 128, 0.25);
    }

    .geoai-header h1 {
        margin: 0;
        font-size: 2.2rem;
    }

    .geoai-header p {
        margin-top: 0.4rem;
        margin-bottom: 0;
        opacity: 0.75;
    }

    .metric-card {
        padding: 1rem;
        border-radius: 10px;
        border: 1px solid rgba(128, 128, 128, 0.25);
        text-align: center;
    }

    .section-title {
        font-size: 1.35rem;
        font-weight: 650;
        margin-top: 1rem;
        margin-bottom: 1rem;
    }

    [data-testid="stSidebar"] {
        border-right: 1px solid rgba(128, 128, 128, 0.2);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# FILE LOADER
# =========================================================

def load_uploaded_file(uploaded_file):
    """Load CSV or LAS well-log file into a pandas DataFrame."""

    filename = uploaded_file.name.lower()

    if filename.endswith(".csv"):
        return pd.read_csv(uploaded_file)

    if filename.endswith(".las"):
        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".las",
        ) as temp_file:
            temp_file.write(uploaded_file.getvalue())
            temp_path = temp_file.name

        try:
            las = lasio.read(temp_path)
            df = las.df().reset_index()

            if "DEPT" in df.columns:
                df = df.rename(columns={"DEPT": "DEPTH"})

            return df

        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)

    raise ValueError(
        "Unsupported file format. Please upload a CSV or LAS file."
    )

# =========================================================
# GEOSCIENCE AGENT ENGINE
# =========================================================

def run_geoscience_analysis(df):
    """
    Deterministic Geoscience Agent.
    Uses available well-log and petrophysical data only.
    Does not invent geological or numerical values.
    """

    import numpy as np
    import pandas as pd

    result = {
        "status": "success",
        "data_summary": {},
        "log_availability": {},
        "quality_flags": [],
        "lithology": [],
        "reservoir_intervals": [],
        "petrophysics": [],
        "findings": [],
        "recommendations": [],
    }

    if df is None or df.empty:
        result["status"] = "no_data"
        result["quality_flags"].append(
            "No well-log dataset is currently loaded."
        )
        return result

    # -----------------------------------------------------
    # Normalize column names
    # -----------------------------------------------------

    data = df.copy()
    data.columns = [
        str(col).strip().upper()
        for col in data.columns
    ]

    # -----------------------------------------------------
    # Basic dataset summary
    # -----------------------------------------------------

    result["data_summary"] = {
        "rows": int(len(data)),
        "columns": int(len(data.columns)),
        "missing_values": int(data.isna().sum().sum()),
        "duplicate_rows": int(data.duplicated().sum()),
    }

    # -----------------------------------------------------
    # Depth information
    # -----------------------------------------------------

    depth_col = None

    for candidate in ["DEPTH", "DEPT", "MD", "TVD"]:
        if candidate in data.columns:
            depth_col = candidate
            break

    if depth_col:
        depth = pd.to_numeric(
            data[depth_col],
            errors="coerce"
        )

        valid_depth = depth.dropna()

        if not valid_depth.empty:
            result["data_summary"]["depth_column"] = depth_col
            result["data_summary"]["depth_min"] = float(
                valid_depth.min()
            )
            result["data_summary"]["depth_max"] = float(
                valid_depth.max()
            )

    else:
        result["quality_flags"].append(
            "No DEPTH/DEPT column was identified."
        )

    # -----------------------------------------------------
    # Log availability
    # -----------------------------------------------------

    expected_logs = [
        "GR",
        "RHOB",
        "NPHI",
        "PEF",
        "PEFZ",
        "RT",
        "RES",
        "ILD",
        "LLD",
        "LLS",
        "DT",
        "DTC",
        "PHI",
        "VSH",
        "SW",
    ]

    for log in expected_logs:
        if log in data.columns:
            numeric = pd.to_numeric(
                data[log],
                errors="coerce"
            )

            result["log_availability"][log] = {
                "available": True,
                "valid_samples": int(numeric.notna().sum()),
                "missing_percent": round(
                    float(numeric.isna().mean() * 100),
                    2
                ),
            }

    # -----------------------------------------------------
    # Quality assessment
    # -----------------------------------------------------

    if result["data_summary"]["missing_values"] > 0:
        result["quality_flags"].append(
            f"Dataset contains "
            f"{result['data_summary']['missing_values']:,} "
            f"missing values."
        )

    if result["data_summary"]["duplicate_rows"] > 0:
        result["quality_flags"].append(
            f"Dataset contains "
            f"{result['data_summary']['duplicate_rows']:,} "
            f"duplicate rows."
        )

    # -----------------------------------------------------
    # GR interpretation
    # -----------------------------------------------------

    gr_available = "GR" in data.columns

    if gr_available:
        gr = pd.to_numeric(
            data["GR"],
            errors="coerce"
        )

        valid_gr = gr.dropna()

        if not valid_gr.empty:

            gr_min = float(valid_gr.min())
            gr_max = float(valid_gr.max())
            gr_median = float(valid_gr.median())

            result["data_summary"]["GR_min"] = gr_min
            result["data_summary"]["GR_max"] = gr_max
            result["data_summary"]["GR_median"] = gr_median

            result["findings"].append(
                f"Gamma Ray ranges from approximately "
                f"{gr_min:.1f} to {gr_max:.1f}, with a "
                f"median of {gr_median:.1f}."
            )

            # Percentile-based screening.
            # This avoids assuming a universal GR cutoff.
            low_gr = float(valid_gr.quantile(0.30))
            high_gr = float(valid_gr.quantile(0.70))

            clean_fraction = float(
                (gr <= low_gr).mean()
            )

            shale_fraction = float(
                (gr >= high_gr).mean()
            )

            result["lithology"].append({
                "method": "relative GR screening",
                "low_GR_threshold": round(low_gr, 2),
                "high_GR_threshold": round(high_gr, 2),
                "lower_GR_fraction": round(clean_fraction, 3),
                "higher_GR_fraction": round(shale_fraction, 3),
            })

            result["findings"].append(
                "Relative Gamma Ray screening indicates "
                f"approximately {clean_fraction * 100:.1f}% "
                "of samples fall in the lower-GR population and "
                f"{shale_fraction * 100:.1f}% in the higher-GR "
                "population."
            )

    else:
        result["quality_flags"].append(
            "Gamma Ray (GR) is not available; "
            "lithology screening is limited."
        )

    # -----------------------------------------------------
    # Porosity / petrophysical interpretation
    # -----------------------------------------------------

    for phi_col in ["PHI", "POROSITY", "DPHI", "NPHI"]:

        if phi_col in data.columns:

            phi = pd.to_numeric(
                data[phi_col],
                errors="coerce"
            ).dropna()

            if not phi.empty:

                result["petrophysics"].append({
                    "parameter": phi_col,
                    "valid_samples": int(len(phi)),
                    "minimum": round(float(phi.min()), 4),
                    "maximum": round(float(phi.max()), 4),
                    "mean": round(float(phi.mean()), 4),
                    "median": round(float(phi.median()), 4),
                })

                result["findings"].append(
                    f"{phi_col} is available for "
                    "porosity-related interpretation; "
                    f"the median value is {float(phi.median()):.4f}."
                )

                break

    # -----------------------------------------------------
    # VSH interpretation
    # -----------------------------------------------------

    if "VSH" in data.columns:

        vsh = pd.to_numeric(
            data["VSH"],
            errors="coerce"
        ).dropna()

        if not vsh.empty:

            result["petrophysics"].append({
                "parameter": "VSH",
                "valid_samples": int(len(vsh)),
                "minimum": round(float(vsh.min()), 4),
                "maximum": round(float(vsh.max()), 4),
                "mean": round(float(vsh.mean()), 4),
                "median": round(float(vsh.median()), 4),
            })

            result["findings"].append(
                "A calculated or supplied VSH curve is available "
                "and can be used for shale-volume screening."
            )

    # -----------------------------------------------------
    # Density-neutron integration
    # -----------------------------------------------------

    if "RHOB" in data.columns and "NPHI" in data.columns:

        rhob = pd.to_numeric(
            data["RHOB"],
            errors="coerce"
        )

        nphi = pd.to_numeric(
            data["NPHI"],
            errors="coerce"
        )

        valid = rhob.notna() & nphi.notna()

        if valid.sum() > 0:

            result["findings"].append(
                "RHOB and NPHI are both available, allowing "
                "density-neutron response to be evaluated "
                "for lithology and porosity interpretation."
            )

    elif "RHOB" in data.columns:

        result["findings"].append(
            "RHOB is available for density-based "
            "formation and porosity interpretation."
        )

    elif "NPHI" in data.columns:

        result["findings"].append(
            "NPHI is available for neutron-porosity "
            "interpretation."
        )

    # -----------------------------------------------------
    # PEF interpretation
    # -----------------------------------------------------

    pef_col = None

    for candidate in ["PEFZ", "PEF"]:
        if candidate in data.columns:
            pef_col = candidate
            break

    if pef_col:

        pef = pd.to_numeric(
            data[pef_col],
            errors="coerce"
        ).dropna()

        if not pef.empty:

            result["findings"].append(
                f"{pef_col} is available and can provide "
                "additional lithology/mineralogical context."
            )

    # -----------------------------------------------------
    # Resistivity / hydrocarbon indicator
    # -----------------------------------------------------

    resistivity_col = None

    for candidate in [
        "RT",
        "RES",
        "ILD",
        "LLD",
        "LLS",
    ]:
        if candidate in data.columns:
            resistivity_col = candidate
            break

    if resistivity_col:

        result["findings"].append(
            f"{resistivity_col} is available for formation "
            "resistivity and fluid-response assessment."
        )

        result["recommendations"].append(
            "Integrate resistivity with porosity and shale-volume "
            "results before making any fluid or hydrocarbon interpretation."
        )

    else:

        result["quality_flags"].append(
            "No commonly named resistivity curve was identified; "
            "fluid-response interpretation is therefore limited."
        )

    # -----------------------------------------------------
    # Reservoir screening
    # -----------------------------------------------------

    if "VSH" in data.columns and "PHI" in data.columns:

        vsh = pd.to_numeric(
            data["VSH"],
            errors="coerce"
        )

        phi = pd.to_numeric(
            data["PHI"],
            errors="coerce"
        )

        valid = vsh.notna() & phi.notna()

        if valid.sum() > 0:

            # Relative screening only.
            # These are not definitive pay cutoffs.
            vsh_limit = float(vsh[valid].quantile(0.40))
            phi_limit = float(phi[valid].quantile(0.60))

            reservoir_flag = (
                valid
                & (vsh <= vsh_limit)
                & (phi >= phi_limit)
            )

            fraction = float(reservoir_flag.mean())

            result["reservoir_intervals"].append({
                "type": "relative reservoir screening",
                "VSH_threshold": round(vsh_limit, 4),
                "PHI_threshold": round(phi_limit, 4),
                "sample_fraction": round(fraction, 3),
            })

            result["findings"].append(
                "Relative reservoir screening identifies "
                f"approximately {fraction * 100:.1f}% of samples "
                "with comparatively lower shale volume and "
                "higher porosity within this dataset."
            )

            result["recommendations"].append(
                "Review the identified intervals against the "
                "original logs and geological context before "
                "classifying them as reservoir/pay."
            )

    elif "GR" in data.columns:

        result["recommendations"].append(
            "Use the relative low-GR intervals as an initial "
            "reservoir-screening guide and verify them using "
            "porosity and resistivity where available."
        )

    # -----------------------------------------------------
    # General recommendations
    # -----------------------------------------------------

    if "GR" not in data.columns:
        result["recommendations"].append(
            "Upload or provide Gamma Ray data for stronger "
            "lithology and shale-volume interpretation."
        )

    if "RHOB" not in data.columns or "NPHI" not in data.columns:
        result["recommendations"].append(
            "RHOB and NPHI coverage would improve "
            "lithology and porosity interpretation."
        )

    if not result["findings"]:
        result["findings"].append(
            "Insufficient recognized log information is "
            "available for automated geoscience interpretation."
        )

    return result

def identify_geoscience_intervals(df, bin_size=25):
    """
    Deterministic interval-based geological screening.

    Uses relative statistics from the uploaded well only.
    This is a screening tool, not a definitive reservoir/pay evaluation.
    """

    data = df.copy()
    data.columns = [str(c).upper().strip() for c in data.columns]

    # -----------------------------
    # Identify depth curve
    # -----------------------------
    depth_col = next(
        (c for c in ["DEPTH", "DEPT", "MD", "TVD"] if c in data.columns),
        None
    )

    if depth_col is None:
        return {
            "success": False,
            "message": "No recognized depth curve was found."
        }

    data[depth_col] = pd.to_numeric(data[depth_col], errors="coerce")
    data = data.dropna(subset=[depth_col]).sort_values(depth_col)

    if data.empty:
        return {
            "success": False,
            "message": "No valid depth values are available."
        }

    # -----------------------------
    # Detect available curves
    # -----------------------------
    gr_col = next(
        (c for c in ["GR", "GAMMA", "GAMMA_RAY"] if c in data.columns),
        None
    )

    rhob_col = next(
        (c for c in ["RHOB", "RHOZ", "DENSITY"] if c in data.columns),
        None
    )

    nphi_col = next(
        (c for c in ["NPHI", "NPOR", "NEUTRON"] if c in data.columns),
        None
    )

    pef_col = next(
        (c for c in ["PEF", "PEFZ"] if c in data.columns),
        None
    )

    vsh_col = next(
        (c for c in ["VSH", "VCL", "SHALE_VOLUME"] if c in data.columns),
        None
    )

    phi_col = next(
        (c for c in ["PHI", "POROSITY", "DPHI"] if c in data.columns),
        None
    )

    # -----------------------------
    # Numeric conversion
    # -----------------------------
    for col in [gr_col, rhob_col, nphi_col, pef_col, vsh_col, phi_col]:
        if col:
            data[col] = pd.to_numeric(data[col], errors="coerce")

    # -----------------------------
    # Create depth bins
    # -----------------------------
    min_depth = float(data[depth_col].min())
    max_depth = float(data[depth_col].max())

    if max_depth <= min_depth:
        return {
            "success": False,
            "message": "Depth range is insufficient for interval analysis."
        }

    data["_INTERVAL"] = (
        ((data[depth_col] - min_depth) / bin_size)
        .astype(int)
        * bin_size
        + min_depth
    )

    # -----------------------------
    # Aggregate each interval
    # -----------------------------
    aggregations = {}

    for col in [gr_col, rhob_col, nphi_col, pef_col, vsh_col, phi_col]:
        if col:
            aggregations[col] = "median"

    if not aggregations:
        return {
            "success": False,
            "message": "No recognized geological log curves are available."
        }

    grouped = data.groupby("_INTERVAL").agg(aggregations)

    counts = data.groupby("_INTERVAL")[depth_col].count()
    grouped["SAMPLES"] = counts

    grouped["START_DEPTH"] = grouped.index
    grouped["END_DEPTH"] = grouped["START_DEPTH"] + bin_size

    # -----------------------------
    # Relative GR screening
    # -----------------------------
    if gr_col and grouped[gr_col].notna().sum() >= 3:

        gr_low = grouped[gr_col].quantile(0.30)
        gr_high = grouped[gr_col].quantile(0.70)

        grouped["GR_SCORE"] = (
            1
            - (
                (grouped[gr_col] - grouped[gr_col].min())
                /
                (
                    grouped[gr_col].max()
                    - grouped[gr_col].min()
                    + 1e-9
                )
            )
        )

        grouped["LOW_GR"] = grouped[gr_col] <= gr_low
        grouped["HIGH_GR"] = grouped[gr_col] >= gr_high

    else:
        grouped["GR_SCORE"] = 0.0
        grouped["LOW_GR"] = False
        grouped["HIGH_GR"] = False

    # -----------------------------
    # Supporting RHOB / NPHI evidence
    # -----------------------------
    grouped["SUPPORT_SCORE"] = 0.0

    if rhob_col and grouped[rhob_col].notna().sum() >= 3:

        rhob_min = grouped[rhob_col].min()
        rhob_max = grouped[rhob_col].max()

        rhob_score = (
            1
            - (
                (grouped[rhob_col] - rhob_min)
                /
                (rhob_max - rhob_min + 1e-9)
            )
        )

        grouped["SUPPORT_SCORE"] += rhob_score.fillna(0) * 0.5

    if nphi_col and grouped[nphi_col].notna().sum() >= 3:

        nphi_min = grouped[nphi_col].min()
        nphi_max = grouped[nphi_col].max()

        nphi_score = (
            1
            - (
                (grouped[nphi_col] - nphi_min)
                /
                (nphi_max - nphi_min + 1e-9)
            )
        )

        grouped["SUPPORT_SCORE"] += nphi_score.fillna(0) * 0.5

    # -----------------------------
    # Combined screening score
    # -----------------------------
    grouped["SCREENING_SCORE"] = (
        grouped["GR_SCORE"] * 0.70
        + grouped["SUPPORT_SCORE"] * 0.30
    )

    # Only lower-GR intervals are candidates
    grouped["CANDIDATE"] = (
        grouped["LOW_GR"]
        & (grouped["SAMPLES"] >= max(3, int(data.shape[0] * 0.001)))
    )

    # -----------------------------
    # Interpretation
    # -----------------------------
    def interpret_interval(row):

        if row["HIGH_GR"]:
            return "Higher-GR / shale-prone screening interval"

        if row["CANDIDATE"]:
            if rhob_col and nphi_col:
                return (
                    "Lower-GR interval with RHOB-NPHI supporting evidence"
                )

            if rhob_col or nphi_col:
                return (
                    "Lower-GR interval with supporting log evidence"
                )

            return "Lower-GR / cleaner-interval screening candidate"

        return "Background interval"

    grouped["INTERPRETATION"] = grouped.apply(
        interpret_interval,
        axis=1
    )

    # -----------------------------
    # Rank candidate intervals
    # -----------------------------
    candidates = grouped[grouped["CANDIDATE"]].copy()

    candidates = candidates.sort_values(
        "SCREENING_SCORE",
        ascending=False
    )

    # Keep top 5
    candidates = candidates.head(5)

    # -----------------------------
    # Output table
    # -----------------------------
    output_columns = [
        "START_DEPTH",
        "END_DEPTH",
        "SAMPLES",
        "SCREENING_SCORE",
        "INTERPRETATION"
    ]

    for col in [
        gr_col,
        rhob_col,
        nphi_col,
        pef_col,
        vsh_col,
        phi_col
    ]:
        if col and col in candidates.columns:
            output_columns.insert(
                3,
                col
            )

    output_columns = list(dict.fromkeys(output_columns))

    candidates = candidates[output_columns].reset_index(drop=True)

    return {
        "success": True,
        "depth_column": depth_col,
        "bin_size": bin_size,
        "total_intervals": len(grouped),
        "candidate_intervals": candidates,
        "all_intervals": grouped.reset_index(drop=True),
        "available_curves": {
            "GR": gr_col,
            "RHOB": rhob_col,
            "NPHI": nphi_col,
            "PEF": pef_col,
            "VSH": vsh_col,
            "PHI": phi_col
        }
    }

# =========================================================
# SESSION STATE
# =========================================================

if "df" not in st.session_state:
    st.session_state.df = None

if "filename" not in st.session_state:
    st.session_state.filename = None

# =========================================================
# ML AGENT
# =========================================================

ml_agent = MLAgent()


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.markdown(
        """
        <div style="
            text-align:center;
            padding:8px 5px 15px 5px;
        ">
            <div style="font-size:42px;">🌍</div>
            <h2 style="margin:0;">GeoAI Copilot</h2>
            <p style="
                margin-top:5px;
                color:#8b949e;
                font-size:13px;
            ">
                Intelligent Well-Log Analysis
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()

    st.markdown("### 🧭 Workspace")

    page = st.radio(
        "Select Module",
        [
            "🏠 Dashboard",
            "📂 Data Manager",
            "📊 QC",
            "⚙️ Normalization",
            "🚨 Outliers",
            "🧮 Petrophysics",
            "📈 Log Viewer",
            "🧠 Geoscience Agent",
            "🤖 AI & ML",
            "🤖 ML Agent",
            "📑 Report",
        ],
        label_visibility="collapsed",
    )

    st.divider()

    st.markdown("### 📂 Dataset")

    uploaded = st.file_uploader(
        "Upload Well-Log Data",
        type=["csv", "las"],
        help="Upload a CSV or LAS well-log file.",
    )

    if uploaded is not None:
        try:
            loaded_df = load_uploaded_file(uploaded)

            st.session_state.df = loaded_df
            st.session_state.filename = uploaded.name

            st.success("Dataset loaded")

        except Exception as e:
            st.error(f"Unable to load file: {e}")

    if st.session_state.filename:
        st.caption(
            f"Active file: {st.session_state.filename}"
        )
    else:
        st.caption("No dataset loaded")

    st.divider()

    st.caption("GeoAI Copilot")
    st.caption("Well-Log • Petrophysics • AI/ML")


# =========================================================
# HEADER
# =========================================================

st.markdown(
    """
    <div class="geoai-header">
        <h1>🌍 GeoAI Copilot</h1>
        <p>
            AI-assisted geoscience, well-log interpretation,
            petrophysics and machine learning workspace
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# ACTIVE DATASET
# =========================================================

df = st.session_state.df


# =========================================================
# DASHBOARD
# =========================================================

if page == "🏠 Dashboard":

    st.markdown(
        '<div class="section-title">🏠 Geoscience Dashboard</div>',
        unsafe_allow_html=True,
    )

    if df is None:

        st.info(
            "👋 Welcome to GeoAI Copilot. "
            "Upload a CSV or LAS well-log file from the sidebar to begin."
        )

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("📂 Data Manager", "Ready")
        c2.metric("📊 QC", "Ready")
        c3.metric("🧮 Petrophysics", "Ready")
        c4.metric("🤖 AI & ML", "Ready")

        st.markdown("### What GeoAI Copilot provides")

        feature_cols = st.columns(3)

        with feature_cols[0]:
            st.markdown(
                """
                **📊 Data & QC**

                • CSV/LAS loading  
                • Missing-value analysis  
                • Duplicate detection  
                • Data validation
                """
            )

        with feature_cols[1]:
            st.markdown(
                """
                **🧮 Petrophysics**

                • Vshale  
                • Porosity  
                • Water saturation  
                • Reservoir parameters
                """
            )

        with feature_cols[2]:
            st.markdown(
                """
                **🤖 AI & ML**

                • Random Forest  
                • Gradient Boosting  
                • ANN/MLP  
                • XGBoost
                """
            )

        st.stop()

    qc = qc_summary(df)

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Rows", f"{qc['rows']:,}")
    c2.metric("Columns", qc["columns"])
    c3.metric("Duplicate Rows", qc["duplicate_rows"])
    c4.metric(
        "Missing Values",
        sum(qc["missing_values"].values())
        if qc["missing_values"]
        else 0,
    )

    st.markdown("### 📁 Active Dataset")

    st.write(
        f"**File:** {st.session_state.filename}"
    )

    st.dataframe(
        df.head(10),
        width="stretch",
    )

    st.success(
        "Dataset successfully loaded and ready for analysis."
    )


# =========================================================
# DATA MANAGER
# =========================================================

elif page == "📂 Data Manager":

    st.markdown(
        '<div class="section-title">📂 Data Manager</div>',
        unsafe_allow_html=True,
    )

    if df is None:
        st.info(
            "Upload a CSV or LAS file from the sidebar."
        )
        st.stop()

    # -----------------------------------------------------
    # DATASET SUMMARY
    # -----------------------------------------------------

    st.markdown("### 📊 Dataset Summary")

    total_rows = len(df)
    total_columns = len(df.columns)

    numeric_columns = df.select_dtypes(
        include="number"
    ).columns.tolist()

    categorical_columns = [
        c for c in df.columns
        if c not in numeric_columns
    ]

    # Well information
    if "WELL" in df.columns:

        well_count = (
            df["WELL"]
            .dropna()
            .astype(str)
            .nunique()
        )

    elif "Well" in df.columns:

        well_count = (
            df["Well"]
            .dropna()
            .astype(str)
            .nunique()
        )

    else:

        well_count = "N/A"

    # Depth information
    if "DEPTH" in df.columns:

        depth_values = pd.to_numeric(
            df["DEPTH"],
            errors="coerce",
        ).dropna()

        if len(depth_values) > 0:

            min_depth = depth_values.min()
            max_depth = depth_values.max()

            depth_range_text = (
                f"{min_depth:,.2f} – "
                f"{max_depth:,.2f}"
            )

        else:

            depth_range_text = "N/A"

    else:

        depth_range_text = "N/A"

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Rows",
        f"{total_rows:,}",
    )

    c2.metric(
        "Columns",
        total_columns,
    )

    c3.metric(
        "Numeric Curves",
        len(numeric_columns),
    )

    c4.metric(
        "Wells",
        well_count,
    )

    st.caption(
        f"Depth interval: **{depth_range_text}**"
    )

    # -----------------------------------------------------
    # DATA PREVIEW
    # -----------------------------------------------------

    st.markdown("### 🔍 Data Preview")

    preview_rows = st.slider(
        "Preview rows",
        min_value=5,
        max_value=100,
        value=20,
        step=5,
    )

    st.dataframe(
        df.head(preview_rows),
        width="stretch",
        height=400,
    )

    # -----------------------------------------------------
    # COLUMN QUALITY
    # -----------------------------------------------------

    st.markdown("### 📋 Column Quality")

    column_info = pd.DataFrame(
        {
            "Column": df.columns,
            "Data Type": [
                str(df[c].dtype)
                for c in df.columns
            ],
            "Missing": [
                int(df[c].isna().sum())
                for c in df.columns
            ],
            "Missing %": [
                round(
                    df[c].isna().mean() * 100,
                    2,
                )
                for c in df.columns
            ],
            "Unique": [
                int(df[c].nunique())
                for c in df.columns
            ],
        }
    )

    st.dataframe(
        column_info,
        width="stretch",
        height=500,
    )

    # -----------------------------------------------------
    # DOWNLOAD DATASET
    # -----------------------------------------------------

    st.markdown("### 💾 Export Dataset")

    csv_data = df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        "📥 Download Current Dataset",
        data=csv_data,
        file_name="geoai_copilot_dataset.csv",
        mime="text/csv",
    )

# =========================================================
# QC
# =========================================================

elif page == "📊 QC":

    st.markdown(
        '<div class="section-title">📊 Data Quality Control</div>',
        unsafe_allow_html=True,
    )

    if df is None:
        st.info(
            "Upload a CSV or LAS dataset first."
        )
        st.stop()

    # -----------------------------------------------------
    # BASIC QC
    # -----------------------------------------------------

    qc = qc_summary(df)

    total_rows = len(df)
    total_columns = len(df.columns)

    duplicate_rows = int(
        df.duplicated().sum()
    )

    total_missing = int(
        df.isna().sum().sum()
    )

    total_cells = (
        total_rows * total_columns
    )

    missing_percentage = (
        total_missing / total_cells * 100
        if total_cells > 0
        else 0
    )

    complete_cells = (
        total_cells - total_missing
    )

    completeness = (
        complete_cells / total_cells * 100
        if total_cells > 0
        else 100
    )

    # -----------------------------------------------------
    # HEALTH METRICS
    # -----------------------------------------------------

    st.markdown("### 🩺 Dataset Health")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Rows",
        f"{total_rows:,}",
    )

    c2.metric(
        "Columns",
        total_columns,
    )

    c3.metric(
        "Completeness",
        f"{completeness:.1f}%",
    )

    c4.metric(
        "Duplicate Rows",
        f"{duplicate_rows:,}",
    )

    # -----------------------------------------------------
    # DATASET STATUS
    # -----------------------------------------------------

    if completeness >= 95:

        st.success(
            "🟢 Dataset quality is high based on "
            "overall completeness."
        )

    elif completeness >= 80:

        st.warning(
            "🟡 Dataset has moderate missing data. "
            "Review affected curves before modelling."
        )

    else:

        st.error(
            "🔴 Dataset contains substantial missing data. "
            "QC and preprocessing are recommended."
        )

    # -----------------------------------------------------
    # MISSING VALUE ANALYSIS
    # -----------------------------------------------------

    st.markdown("### 🚨 Missing-Value Analysis")

    missing_df = pd.DataFrame(
        {
            "Column": df.columns,
            "Missing Values": [
                int(df[c].isna().sum())
                for c in df.columns
            ],
            "Missing %": [
                round(
                    df[c].isna().mean() * 100,
                    2,
                )
                for c in df.columns
            ],
            "Available Values": [
                int(df[c].notna().sum())
                for c in df.columns
            ],
        }
    )

    missing_df = missing_df.sort_values(
        "Missing %",
        ascending=False,
    )

    if total_missing == 0:

        st.success(
            "✅ No missing values detected."
        )

    else:

        st.dataframe(
            missing_df,
            width="stretch",
            height=400,
        )

        # -------------------------------------------------
        # MISSING VALUE CHART
        # -------------------------------------------------

        chart_df = missing_df[
            missing_df["Missing Values"] > 0
        ].head(20)

        if not chart_df.empty:

            fig_missing = go.Figure()

            fig_missing.add_trace(
                go.Bar(
                    x=chart_df["Missing %"],
                    y=chart_df["Column"],
                    orientation="h",
                    text=[
                        f"{v:.1f}%"
                        for v in chart_df[
                            "Missing %"
                        ]
                    ],
                    textposition="auto",
                )
            )

            fig_missing.update_layout(
                title="Missing Values by Curve",
                xaxis_title="Missing (%)",
                yaxis_title="Curve",
                height=550,
                margin=dict(
                    l=120,
                    r=30,
                    t=70,
                    b=50,
                ),
            )

            st.plotly_chart(
                fig_missing,
                width="stretch",
            )

    # -----------------------------------------------------
    # HIGH-MISSING CURVES
    # -----------------------------------------------------

    st.markdown(
        "### ⚠️ Curves Requiring Attention"
    )

    threshold = st.slider(
        "Missing-value warning threshold (%)",
        min_value=1,
        max_value=100,
        value=30,
        step=1,
    )

    problematic = missing_df[
        missing_df["Missing %"] >= threshold
    ]

    if problematic.empty:

        st.success(
            "No curves exceed the selected "
            "missing-value threshold."
        )

    else:

        st.warning(
            f"{len(problematic)} curve(s) exceed "
            f"{threshold}% missing values."
        )

        st.dataframe(
            problematic,
            width="stretch",
        )

    # -----------------------------------------------------
    # DUPLICATE ROWS
    # -----------------------------------------------------

    st.markdown("### 🔁 Duplicate Records")

    if duplicate_rows == 0:

        st.success(
            "No duplicate rows detected."
        )

    else:

        st.warning(
            f"{duplicate_rows:,} duplicate rows "
            "were detected."
        )

        show_duplicates = st.checkbox(
            "Show duplicate records"
        )

        if show_duplicates:

            duplicate_df = df[
                df.duplicated(
                    keep=False
                )
            ]

            st.dataframe(
                duplicate_df.head(100),
                width="stretch",
            )

    # -----------------------------------------------------
    # NUMERIC SUMMARY
    # -----------------------------------------------------

    st.markdown("### 📈 Numeric Curve Statistics")

    numeric_columns = df.select_dtypes(
        include="number"
    ).columns.tolist()

    if numeric_columns:

        stats = df[
            numeric_columns
        ].describe().T

        stats = stats[
            [
                "count",
                "mean",
                "std",
                "min",
                "25%",
                "50%",
                "75%",
                "max",
            ]
        ]

        st.dataframe(
            stats,
            width="stretch",
        )

    else:

        st.info(
            "No numeric curves are available."
        )


# =========================================================
# NORMALIZATION
# =========================================================

elif page == "⚙️ Normalization":

    st.markdown(
        '<div class="section-title">⚙️ Well-Log Normalization</div>',
        unsafe_allow_html=True,
    )

    if df is None:
        st.info(
            "Upload a CSV or LAS dataset first."
        )
        st.stop()

    st.markdown(
        """
        Normalize numerical well-log curves before
        statistical analysis or machine learning.
        
        **Original curves are preserved.**
        Normalized curves are added as new columns.
        """
    )

    # -----------------------------------------------------
    # AVAILABLE CURVES
    # -----------------------------------------------------

    numeric_columns = df.select_dtypes(
        include="number"
    ).columns.tolist()

    if not numeric_columns:

        st.warning(
            "No numeric well-log curves are available."
        )
        st.stop()

    default_curves = [
        c
        for c in [
            "GR",
            "RHOB",
            "NPHI",
            "PEFZ",
            "DT",
            "HLLD",
            "LLD",
        ]
        if c in numeric_columns
    ]

    selected_columns = st.multiselect(
        "Select curves to normalize",
        numeric_columns,
        default=default_curves,
    )

    if not selected_columns:

        st.info(
            "Select at least one curve."
        )
        st.stop()

    # -----------------------------------------------------
    # NORMALIZATION METHOD
    # -----------------------------------------------------

    method = st.radio(
        "Normalization Method",
        [
            "Min-Max (0–1)",
            "Z-Score (Standardization)",
        ],
        horizontal=True,
    )

    # -----------------------------------------------------
    # PREVIEW
    # -----------------------------------------------------

    st.markdown("### 👁️ Preview")

    preview_data = df[
        selected_columns
    ].head(20).copy()

    st.dataframe(
        preview_data,
        width="stretch",
    )

    # -----------------------------------------------------
    # APPLY
    # -----------------------------------------------------

    if st.button(
        "⚙️ Apply Normalization",
        type="primary",
    ):

        normalized_df = df.copy()

        created_columns = []

        for column in selected_columns:

            values = pd.to_numeric(
                normalized_df[column],
                errors="coerce",
            )

            if method == "Min-Max (0–1)":

                minimum = values.min()
                maximum = values.max()

                if pd.isna(minimum) or pd.isna(maximum):

                    continue

                if maximum == minimum:

                    normalized_values = (
                        values * 0
                    )

                else:

                    normalized_values = (
                        values - minimum
                    ) / (
                        maximum - minimum
                    )

                new_column = (
                    f"{column}_NORM"
                )

            else:

                mean = values.mean()
                std = values.std()

                if pd.isna(mean):

                    continue

                if pd.isna(std) or std == 0:

                    normalized_values = (
                        values * 0
                    )

                else:

                    normalized_values = (
                        values - mean
                    ) / std

                new_column = (
                    f"{column}_NORM"
                )

            normalized_df[
                new_column
            ] = normalized_values

            created_columns.append(
                new_column
            )

        # -------------------------------------------------
        # SAVE TO SESSION
        # -------------------------------------------------

        if created_columns:

            st.session_state.df = (
                normalized_df
            )

            df = normalized_df

            st.success(
                f"Normalization completed for "
                f"{len(created_columns)} curve(s)."
            )

            # ---------------------------------------------
            # RESULT SUMMARY
            # ---------------------------------------------

            st.markdown(
                "### 📊 Normalization Results"
            )

            result_columns = []

            for original, normalized in zip(
                selected_columns,
                created_columns,
            ):

                result_columns.append(
                    {
                        "Original Curve": original,
                        "Normalized Curve": normalized,
                        "Method": method,
                    }
                )

            result_table = pd.DataFrame(
                result_columns
            )

            st.dataframe(
                result_table,
                width="stretch",
            )

            # ---------------------------------------------
            # BEFORE / AFTER
            # ---------------------------------------------

            st.markdown(
                "### 🔍 Before vs After"
            )

            comparison_columns = []

            for column in selected_columns:

                normalized_column = (
                    f"{column}_NORM"
                )

                if normalized_column in normalized_df:

                    comparison_columns.extend(
                        [
                            column,
                            normalized_column,
                        ]
                    )

            st.dataframe(
                normalized_df[
                    comparison_columns
                ].head(20),
                width="stretch",
            )

            # ---------------------------------------------
            # DOWNLOAD
            # ---------------------------------------------

            csv_data = (
                normalized_df
                .to_csv(index=False)
                .encode("utf-8")
            )

            st.download_button(
                "📥 Download Normalized Dataset",
                data=csv_data,
                file_name=(
                    "geoai_normalized_dataset.csv"
                ),
                mime="text/csv",
            )

        else:

            st.warning(
                "No normalized curves were created."
            )

# =========================================================
# OUTLIERS
# =========================================================

elif page == "🚨 Outliers":

    st.markdown(
        '<div class="section-title">🚨 Well-Log Outlier Detection</div>',
        unsafe_allow_html=True,
    )

    if df is None:
        st.info(
            "Upload a CSV or LAS dataset first."
        )
        st.stop()

    st.markdown(
        """
        Identify anomalous well-log measurements using
        statistical methods. Raw data is preserved;
        detected observations are only **flagged**.
        """
    )

    # -----------------------------------------------------
    # AVAILABLE CURVES
    # -----------------------------------------------------

    numeric_columns = df.select_dtypes(
        include="number"
    ).columns.tolist()

    if not numeric_columns:

        st.warning(
            "No numeric curves are available."
        )
        st.stop()

    preferred_curves = [
        c
        for c in [
            "GR",
            "RHOB",
            "NPHI",
            "PEFZ",
            "DT",
            "HLLD",
            "LLD",
        ]
        if c in numeric_columns
    ]

    default_curve = (
        preferred_curves[0]
        if preferred_curves
        else numeric_columns[0]
    )

    selected_column = st.selectbox(
        "Select Well-Log Curve",
        numeric_columns,
        index=numeric_columns.index(
            default_curve
        ),
    )

    # -----------------------------------------------------
    # METHOD
    # -----------------------------------------------------

    method = st.radio(
        "Detection Method",
        [
            "IQR",
            "Z-Score",
        ],
        horizontal=True,
    )

    # -----------------------------------------------------
    # PARAMETERS
    # -----------------------------------------------------

    if method == "IQR":

        multiplier = st.slider(
            "IQR Multiplier",
            min_value=1.0,
            max_value=3.0,
            value=1.5,
            step=0.1,
        )

    else:

        z_threshold = st.slider(
            "Z-Score Threshold",
            min_value=2.0,
            max_value=5.0,
            value=3.0,
            step=0.1,
        )

    # -----------------------------------------------------
    # NUMERIC VALUES
    # -----------------------------------------------------

    values = pd.to_numeric(
        df[selected_column],
        errors="coerce",
    )

    valid_values = values.dropna()

    if valid_values.empty:

        st.warning(
            f"No valid numeric values found in {selected_column}."
        )
        st.stop()

    # -----------------------------------------------------
    # DETECT OUTLIERS
    # -----------------------------------------------------

    if method == "IQR":

        q1 = valid_values.quantile(0.25)
        q3 = valid_values.quantile(0.75)

        iqr = q3 - q1

        lower_bound = (
            q1 - multiplier * iqr
        )

        upper_bound = (
            q3 + multiplier * iqr
        )

        outlier_mask = (
            (values < lower_bound)
            | (values > upper_bound)
        )

    else:

        mean = valid_values.mean()
        std = valid_values.std()

        if std == 0 or pd.isna(std):

            outlier_mask = pd.Series(
                False,
                index=df.index,
            )

        else:

            z_scores = (
                values - mean
            ) / std

            outlier_mask = (
                z_scores.abs()
                > z_threshold
            )

            lower_bound = (
                mean - z_threshold * std
            )

            upper_bound = (
                mean + z_threshold * std
            )

    # Ensure missing values are not
    # classified as outliers.
    outlier_mask = (
        outlier_mask
        & values.notna()
    )

    normal_mask = (
        values.notna()
        & ~outlier_mask
    )

    outlier_count = int(
        outlier_mask.sum()
    )

    normal_count = int(
        normal_mask.sum()
    )

    valid_count = int(
        values.notna().sum()
    )

    outlier_percentage = (
        outlier_count
        / valid_count
        * 100
        if valid_count > 0
        else 0
    )

    # -----------------------------------------------------
    # SUMMARY METRICS
    # -----------------------------------------------------

    st.markdown("### 📊 Detection Summary")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Valid Values",
        f"{valid_count:,}",
    )

    c2.metric(
        "Normal Values",
        f"{normal_count:,}",
    )

    c3.metric(
        "Outliers",
        f"{outlier_count:,}",
    )

    c4.metric(
        "Outlier %",
        f"{outlier_percentage:.2f}%",
    )

    # -----------------------------------------------------
    # STATISTICAL LIMITS
    # -----------------------------------------------------

    st.markdown(
        "### 📏 Detection Limits"
    )

    if method == "IQR":

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Q1",
            f"{q1:.4g}",
        )

        c2.metric(
            "Q3",
            f"{q3:.4g}",
        )

        c3.metric(
            "Lower Limit",
            f"{lower_bound:.4g}",
        )

        c4.metric(
            "Upper Limit",
            f"{upper_bound:.4g}",
        )

    else:

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Mean",
            f"{mean:.4g}",
        )

        c2.metric(
            "Std. Dev.",
            f"{std:.4g}",
        )

        c3.metric(
            "Limits",
            f"{lower_bound:.4g} to {upper_bound:.4g}",
        )

    # -----------------------------------------------------
    # FLAGGED DATA
    # -----------------------------------------------------

    flagged_df = df.copy()

    flag_column = (
        f"{selected_column}_OUTLIER"
    )

    flagged_df[flag_column] = (
        outlier_mask
        .map(
            {
                True: "OUTLIER",
                False: "NORMAL",
            }
        )
    )

    # -----------------------------------------------------
    # DEPTH VISUALIZATION
    # -----------------------------------------------------

    if "DEPTH" in df.columns:

        st.markdown(
            "### 📈 Outlier Depth Profile"
        )

        depth_values = pd.to_numeric(
            df["DEPTH"],
            errors="coerce",
        )

        valid_plot = (
            values.notna()
            & depth_values.notna()
        )

        if valid_plot.any():

            normal_plot = valid_plot & ~outlier_mask
            outlier_plot = valid_plot & outlier_mask

            fig = go.Figure()

            fig.add_trace(
                go.Scatter(
                    x=values[normal_plot],
                    y=depth_values[normal_plot],
                    mode="markers",
                    name="Normal",
                    marker=dict(
                        size=4,
                    ),
                    hovertemplate=(
                        f"{selected_column}: %{{x}}"
                        "<br>Depth: %{y}"
                        "<extra>Normal</extra>"
                    ),
                )
            )

            fig.add_trace(
                go.Scatter(
                    x=values[outlier_plot],
                    y=depth_values[outlier_plot],
                    mode="markers",
                    name="Outlier",
                    marker=dict(
                        size=8,
                        symbol="x",
                    ),
                    hovertemplate=(
                        f"{selected_column}: %{{x}}"
                        "<br>Depth: %{y}"
                        "<extra>Outlier</extra>"
                    ),
                )
            )

            fig.update_yaxes(
                title="Depth",
                autorange="reversed",
            )

            fig.update_xaxes(
                title=selected_column,
            )

            fig.update_layout(
                height=750,
                hovermode="closest",
                margin=dict(
                    l=60,
                    r=30,
                    t=50,
                    b=50,
                ),
            )

            st.plotly_chart(
                fig,
                width="stretch",
            )

    # -----------------------------------------------------
    # OUTLIER TABLE
    # -----------------------------------------------------

    st.markdown(
        "### 🚨 Detected Outlier Records"
    )

    outlier_records = flagged_df[
        flagged_df[flag_column]
        == "OUTLIER"
    ].copy()

    if outlier_records.empty:

        st.success(
            "No outliers were detected."
        )

    else:

        st.dataframe(
            outlier_records.head(200),
            width="stretch",
            height=400,
        )

    # -----------------------------------------------------
    # SAVE FLAGGED DATA
    # -----------------------------------------------------

    if st.button(
        "🏷️ Save Outlier Flags",
        type="primary",
    ):

        st.session_state.df = (
            flagged_df
        )

        df = flagged_df

        st.success(
            f"Outlier flags saved as "
            f"`{flag_column}`."
        )

        csv_data = (
            flagged_df
            .to_csv(index=False)
            .encode("utf-8")
        )

        st.download_button(
            "📥 Download Flagged Dataset",
            data=csv_data,
            file_name=(
                "geoai_outlier_flagged_dataset.csv"
            ),
            mime="text/csv",
        )

# =========================================================
# PETROPHYSICS
# =========================================================

elif page == "🧮 Petrophysics":

    st.markdown(
        '<div class="section-title">🧮 Petrophysical Analysis</div>',
        unsafe_allow_html=True,
    )

    if df is None:
        st.info(
            "Upload a CSV or LAS dataset first."
        )
        st.stop()

    st.markdown(
        """
        Calculate commonly used petrophysical parameters from
        available well-log curves. Calculations are performed only
        when the required input curves are available.
        """
    )

    # -----------------------------------------------------
    # AVAILABLE CURVES
    # -----------------------------------------------------

    available_columns = df.columns.tolist()

    numeric_columns = df.select_dtypes(
        include="number"
    ).columns.tolist()

    # -----------------------------------------------------
    # INPUT CURVE DETECTION
    # -----------------------------------------------------

    def find_curve(candidates):

        for candidate in candidates:

            if candidate in available_columns:
                return candidate

        # Case-insensitive matching
        lower_map = {
            str(col).lower(): col
            for col in available_columns
        }

        for candidate in candidates:

            if candidate.lower() in lower_map:
                return lower_map[candidate.lower()]

        return None

    gr_curve = find_curve(
        [
            "GR",
            "CGR",
            "GRC",
            "SGR",
        ]
    )

    rhob_curve = find_curve(
        [
            "RHOB",
            "RHOZ",
            "DEN",
            "DENS",
        ]
    )

    nphi_curve = find_curve(
        [
            "NPHI",
            "TNPH",
            "NPOR",
            "NEUT",
        ]
    )

    rt_curve = find_curve(
        [
            "RT",
            "TRUE_RES",
            "RESDEEP",
            "RILD",
            "RLLD",
            "LLD",
            "HLLD",
            "ILD",
        ]
    )

    # -----------------------------------------------------
    # CURVE AVAILABILITY
    # -----------------------------------------------------

    st.markdown("### 📋 Available Petrophysical Inputs")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "GR",
        gr_curve if gr_curve else "Not found",
    )

    c2.metric(
        "RHOB",
        rhob_curve if rhob_curve else "Not found",
    )

    c3.metric(
        "NPHI",
        nphi_curve if nphi_curve else "Not found",
    )

    c4.metric(
        "Resistivity",
        rt_curve if rt_curve else "Not found",
    )

    st.divider()

    # -----------------------------------------------------
    # PETROPHYSICAL PARAMETERS
    # -----------------------------------------------------

    st.markdown("### ⚙️ Calculation Parameters")

    p1, p2, p3 = st.columns(3)

    with p1:

        st.markdown("**Formation / Matrix**")

        gr_min = st.number_input(
            "GR Minimum",
            value=0.0,
            step=1.0,
        )

        gr_max = st.number_input(
            "GR Maximum",
            value=150.0,
            step=1.0,
        )

        matrix_density = st.number_input(
            "Matrix Density (g/cc)",
            value=2.65,
            min_value=1.0,
            max_value=3.5,
            step=0.01,
        )

    with p2:

        st.markdown("**Fluid Properties**")

        fluid_density = st.number_input(
            "Fluid Density (g/cc)",
            value=1.0,
            min_value=0.1,
            max_value=2.0,
            step=0.01,
        )

        shale_density = st.number_input(
            "Shale Density (g/cc)",
            value=2.65,
            min_value=1.0,
            max_value=3.5,
            step=0.01,
        )

        rw = st.number_input(
            "Rw (ohm-m)",
            value=0.05,
            min_value=0.0001,
            max_value=10.0,
            step=0.01,
        )

    with p3:

        st.markdown("**Archie Parameters**")

        archie_a = st.number_input(
            "Archie a",
            value=1.0,
            min_value=0.01,
            max_value=10.0,
            step=0.1,
        )

        archie_m = st.number_input(
            "Archie m",
            value=2.0,
            min_value=1.0,
            max_value=5.0,
            step=0.1,
        )

        archie_n = st.number_input(
            "Archie n",
            value=2.0,
            min_value=1.0,
            max_value=5.0,
            step=0.1,
        )

    st.divider()

    # -----------------------------------------------------
    # CALCULATION SELECTION
    # -----------------------------------------------------

    st.markdown("### 🧮 Select Calculations")

    calculations = st.multiselect(
        "Petrophysical Parameters",
        [
            "Vshale",
            "Density Porosity",
            "Neutron-Density Crossover",
            "Effective Porosity",
            "Water Saturation",
            "Hydrocarbon Saturation",
            "Bulk Volume Water",
        ],
        default=[
            "Vshale",
            "Density Porosity",
            "Neutron-Density Crossover",
            "Effective Porosity",
        ],
    )

    if not calculations:

        st.info(
            "Select at least one petrophysical calculation."
        )
        st.stop()

    # -----------------------------------------------------
    # WORKING DATASET
    # -----------------------------------------------------

    result_df = df.copy()

    calculation_notes = []

    # -----------------------------------------------------
    # VSHale
    # -----------------------------------------------------

    if "Vshale" in calculations:

        if gr_curve is None:

            st.warning(
                "Vshale cannot be calculated because no GR curve "
                "was detected."
            )

        elif gr_max <= gr_min:

            st.warning(
                "GR Maximum must be greater than GR Minimum."
            )

        else:

            gr = pd.to_numeric(
                result_df[gr_curve],
                errors="coerce",
            )

            vsh = (
                (gr - gr_min)
                / (gr_max - gr_min)
            )

            result_df["VSH"] = (
                vsh.clip(0, 1)
            )

            calculation_notes.append(
                "VSH calculated using the linear Gamma Ray method."
            )

    # -----------------------------------------------------
    # DENSITY POROSITY
    # -----------------------------------------------------

    if "Density Porosity" in calculations:

        if rhob_curve is None:

            st.warning(
                "Density Porosity cannot be calculated because "
                "no RHOB curve was detected."
            )

        elif matrix_density <= fluid_density:

            st.warning(
                "Matrix density must be greater than fluid density."
            )

        else:

            rhob = pd.to_numeric(
                result_df[rhob_curve],
                errors="coerce",
            )

            phid = (
                matrix_density - rhob
            ) / (
                matrix_density - fluid_density
            )

            result_df["PHID"] = (
                phid.clip(0, 1)
            )

            calculation_notes.append(
                "Density porosity calculated from RHOB using "
                "the selected matrix and fluid densities."
            )

    # -----------------------------------------------------
    # NEUTRON-DENSITY CROSSOVER
    # -----------------------------------------------------

    if "Neutron-Density Crossover" in calculations:

        if (
            rhob_curve is None
            or nphi_curve is None
        ):

            st.warning(
                "Neutron-Density crossover requires both "
                "RHOB and NPHI."
            )

        else:

            rhob = pd.to_numeric(
                result_df[rhob_curve],
                errors="coerce",
            )

            nphi = pd.to_numeric(
                result_df[nphi_curve],
                errors="coerce",
            )

            if "PHID" not in result_df.columns:

                phid = (
                    matrix_density - rhob
                ) / (
                    matrix_density - fluid_density
                )

                phid = phid.clip(0, 1)

            else:

                phid = result_df["PHID"]

            result_df["ND_CROSSOVER"] = (
                nphi - phid
            )

            result_df["ND_CROSSOVER_FLAG"] = (
                result_df["ND_CROSSOVER"] > 0.05
            ).map(
                {
                    True: "POSSIBLE_GAS",
                    False: "NORMAL",
                }
            )

            calculation_notes.append(
                "Neutron-density crossover is represented as "
                "NPHI minus density porosity. Positive crossover "
                "may indicate gas effect, but should be interpreted "
                "with lithology and borehole/environmental corrections."
            )

    # -----------------------------------------------------
    # EFFECTIVE POROSITY
    # -----------------------------------------------------

    if "Effective Porosity" in calculations:

        if (
            "PHID" not in result_df.columns
            and nphi_curve is None
        ):

            st.warning(
                "Effective porosity requires density porosity "
                "or NPHI."
            )

        elif "PHID" in result_df.columns:

            phie = result_df["PHID"].copy()

            if "VSH" in result_df.columns:

                phie = (
                    phie
                    * (
                        1
                        - result_df["VSH"]
                    )
                )

                calculation_notes.append(
                    "Effective porosity estimated by shale-correcting "
                    "density porosity using VSH."
                )

            else:

                calculation_notes.append(
                    "Effective porosity currently equals density "
                    "porosity because VSH was not calculated."
                )

            result_df["PHIE"] = (
                phie.clip(0, 1)
            )

        else:

            nphi = pd.to_numeric(
                result_df[nphi_curve],
                errors="coerce",
            )

            phie = nphi.clip(0, 1)

            if "VSH" in result_df.columns:

                phie = (
                    phie
                    * (
                        1
                        - result_df["VSH"]
                    )
                )

            result_df["PHIE"] = (
                phie.clip(0, 1)
            )

            calculation_notes.append(
                "Effective porosity estimated from NPHI with "
                "optional shale correction."
            )

    # -----------------------------------------------------
    # WATER SATURATION
    # -----------------------------------------------------

    if "Water Saturation" in calculations:

        if rt_curve is None:

            st.warning(
                "Water Saturation cannot be calculated because "
                "no deep resistivity curve was detected."
            )

        elif "PHIE" not in result_df.columns:

            st.warning(
                "Water Saturation requires Effective Porosity. "
                "Please select Effective Porosity."
            )

        else:

            rt = pd.to_numeric(
                result_df[rt_curve],
                errors="coerce",
            )

            phi = pd.to_numeric(
                result_df["PHIE"],
                errors="coerce",
            )

            # Archie equation:
            #
            # Sw = ((a * Rw) / (Rt * Phi^m))^(1/n)

            denominator = (
                rt
                * (
                    phi
                    ** archie_m
                )
            )

            valid_archie = (
                denominator > 0
            ) & (
                rt > 0
            ) & (
                phi > 0
            )

            sw = pd.Series(
                pd.NA,
                index=result_df.index,
                dtype="Float64",
            )

            sw.loc[valid_archie] = (
                (
                    (
                        archie_a
                        * rw
                    )
                    / denominator.loc[
                        valid_archie
                    ]
                )
                ** (
                    1
                    / archie_n
                )
            )

            result_df["SW"] = (
                sw
                .astype(float)
                .clip(0, 1)
            )

            calculation_notes.append(
                "Water saturation calculated using Archie equation "
                "with user-specified a, m, n and Rw. This is an "
                "interpretive estimate and may require shaly-sand "
                "or formation-specific corrections."
            )

    # -----------------------------------------------------
    # HYDROCARBON SATURATION
    # -----------------------------------------------------

    if "Hydrocarbon Saturation" in calculations:

        if "SW" not in result_df.columns:

            st.warning(
                "Hydrocarbon Saturation requires Water Saturation."
            )

        else:

            result_df["SH"] = (
                1
                - result_df["SW"]
            )

            calculation_notes.append(
                "Hydrocarbon saturation calculated as 1 - Sw."
            )

    # -----------------------------------------------------
    # BULK VOLUME WATER
    # -----------------------------------------------------

    if "Bulk Volume Water" in calculations:

        if (
            "SW" not in result_df.columns
            or "PHIE" not in result_df.columns
        ):

            st.warning(
                "Bulk Volume Water requires both "
                "Effective Porosity and Water Saturation."
            )

        else:

            result_df["BVW"] = (
                result_df["PHIE"]
                * result_df["SW"]
            )

            calculation_notes.append(
                "Bulk Volume Water calculated as PHIE × Sw."
            )

    # -----------------------------------------------------
    # RESULT SUMMARY
    # -----------------------------------------------------

    generated_columns = [
        column
        for column in [
            "VSH",
            "PHID",
            "ND_CROSSOVER",
            "ND_CROSSOVER_FLAG",
            "PHIE",
            "SW",
            "SH",
            "BVW",
        ]
        if column in result_df.columns
    ]

    if not generated_columns:

        st.warning(
            "No petrophysical parameters were generated. "
            "Check the available input curves and selected calculations."
        )
        st.stop()

    st.markdown(
        "### 📊 Petrophysical Results"
    )

    metric_columns = [
        column
        for column in [
            "VSH",
            "PHID",
            "PHIE",
            "SW",
            "SH",
            "BVW",
        ]
        if column in result_df.columns
    ]

    metric_values = []

    for column in metric_columns:

        series = pd.to_numeric(
            result_df[column],
            errors="coerce",
        )

        if series.notna().any():

            metric_values.append(
                (
                    column,
                    series.mean(),
                )
            )

    if metric_values:

        metric_cols = st.columns(
            min(4, len(metric_values))
        )

        for index, (
            column,
            value,
        ) in enumerate(metric_values[:4]):

            metric_cols[index].metric(
                f"Mean {column}",
                f"{value:.3f}",
            )

    # -----------------------------------------------------
    # RESULT TABLE
    # -----------------------------------------------------

    st.markdown(
        "### 🔎 Calculated Curves"
    )

    preview_columns = []

    if "DEPTH" in result_df.columns:
        preview_columns.append("DEPTH")

    preview_columns.extend(
        generated_columns
    )

    st.dataframe(
        result_df[
            preview_columns
        ].head(500),
        width="stretch",
        height=400,
    )

    # -----------------------------------------------------
    # PETROPHYSICAL PLOTS
    # -----------------------------------------------------

    if "DEPTH" in result_df.columns:

        st.markdown(
            "### 📈 Petrophysical Profile"
        )

        depth = pd.to_numeric(
            result_df["DEPTH"],
            errors="coerce",
        )

        profile_columns = [
            column
            for column in [
                "VSH",
                "PHID",
                "PHIE",
                "SW",
            ]
            if column in result_df.columns
        ]

        if profile_columns:

            fig = make_subplots(
                rows=1,
                cols=len(profile_columns),
                shared_yaxes=True,
                horizontal_spacing=0.03,
            )

            for index, column in enumerate(
                profile_columns,
                start=1,
            ):

                values = pd.to_numeric(
                    result_df[column],
                    errors="coerce",
                )

                valid = (
                    depth.notna()
                    & values.notna()
                )

                fig.add_trace(
                    go.Scatter(
                        x=values[valid],
                        y=depth[valid],
                        mode="lines",
                        name=column,
                        hovertemplate=(
                            f"{column}: %{{x:.3f}}"
                            "<br>Depth: %{y:.2f}"
                            "<extra></extra>"
                        ),
                    ),
                    row=1,
                    col=index,
                )

                fig.update_xaxes(
                    title_text=column,
                    row=1,
                    col=index,
                )

            fig.update_yaxes(
                title_text="Depth",
                autorange="reversed",
            )

            fig.update_layout(
                height=800,
                showlegend=False,
                margin=dict(
                    l=60,
                    r=30,
                    t=40,
                    b=50,
                ),
            )

            st.plotly_chart(
                fig,
                width="stretch",
            )

    # -----------------------------------------------------
    # IMPORTANT NOTES
    # -----------------------------------------------------

    st.markdown(
        "### 📝 Important Notes"
    )

    for note in calculation_notes:

        st.info(
            f"ℹ️ {note}"
        )

    st.warning(
        """
        **Interpretation caution:** These calculations are screening/
        interpretation estimates. Formation-specific parameters,
        lithology, borehole conditions, environmental corrections,
        mineralogy, and local calibration should be considered before
        using the results for reservoir or development decisions.
        """
    )

    # -----------------------------------------------------
    # SAVE RESULTS
    # -----------------------------------------------------

    if st.button(
        "💾 Save Petrophysical Results",
        type="primary",
    ):

        st.session_state["df"] = result_df.copy()
        st.session_state["petrophysics_df"] = result_df.copy()
        st.session_state["petrophysics_saved"] = True

        st.write(
            "DEBUG SAVE — Petrophysics columns:",
            list(
                st.session_state["petrophysics_df"].columns
            )
        )

        df = result_df

        st.success(
            "Petrophysical parameters have been added to the working dataset."
        )

        csv_data = (
            result_df
            .to_csv(index=False)
            .encode("utf-8")
        )

        st.download_button(
            "📥 Download Petrophysical Dataset",
            data=csv_data,
            file_name=(
                "geoai_petrophysical_results.csv"
            ),
            mime="text/csv",
        )

## =========================================================
# LOG VIEWER
# =========================================================

elif page == "📈 Log Viewer":

    st.markdown(
        '<div class="section-title">📈 Interactive Well-Log Viewer</div>',
        unsafe_allow_html=True,
    )

    if df is None:
        st.info(
            "Upload a CSV or LAS dataset first."
        )
        st.stop()

    # -----------------------------------------------------
    # GEOSCIENCE AGENT INTERVAL
    # -----------------------------------------------------

    agent_interval = None

    try:

        agent_result = identify_geoscience_intervals(
            df,
            bin_size=25
        )

        if agent_result["success"]:

            candidate_intervals = agent_result[
                "candidate_intervals"
            ]

            if not candidate_intervals.empty:

                agent_interval = candidate_intervals.iloc[0]

    except Exception:

        agent_interval = None

    st.markdown(
        """
        Interactive visualization of well-log curves against depth.
        Select the curves and depth interval you want to investigate.
        """
    )

    # -----------------------------------------------------
    # DEPTH DETECTION
    # -----------------------------------------------------

    depth_candidates = [
        "DEPTH",
        "DEPT",
        "Depth",
        "depth",
        "MD",
        "TVD",
        "TVDSS",
    ]

    depth_column = None

    for candidate in depth_candidates:

        if candidate in df.columns:
            depth_column = candidate
            break

    if depth_column is None:

        st.warning(
            "No depth column was detected. "
            "A depth column such as DEPTH or DEPT is required "
            "for professional well-log visualization."
        )

        st.dataframe(
            df.head(100),
            width="stretch",
        )

        st.stop()

    # -----------------------------------------------------
    # DEPTH DATA
    # -----------------------------------------------------

    depth = pd.to_numeric(
        df[depth_column],
        errors="coerce",
    )

    valid_depth = depth.notna()

    if not valid_depth.any():

        st.error(
            f"The column `{depth_column}` does not contain "
            "valid numeric depth values."
        )

        st.stop()

    depth_min = float(
        depth[valid_depth].min()
    )

    depth_max = float(
        depth[valid_depth].max()
    )

    # -----------------------------------------------------
    # VIEW CONTROLS
    # -----------------------------------------------------

    st.markdown(
        "### ⚙️ Log Display Controls"
    )

    c1, c2 = st.columns(2)

    with c1:

        start_depth = st.number_input(
            "Start Depth",
            min_value=depth_min,
            max_value=depth_max,
            value=(
                float(agent_interval["START_DEPTH"])
                if agent_interval is not None
                else depth_min
            ),
        )

    with c2:

        end_depth = st.number_input(
            "End Depth",
            min_value=depth_min,
            max_value=depth_max,
            value=(
                float(agent_interval["END_DEPTH"])
                if agent_interval is not None
                else depth_max
            ),
        )

    # -----------------------------------------------------
    # AGENT RECOMMENDATION
    # -----------------------------------------------------

    if agent_interval is not None:

        agent_start = float(
            agent_interval["START_DEPTH"]
        )

        agent_end = float(
            agent_interval["END_DEPTH"]
        )

        st.success(
            f"""
            🧠 **Geoscience Agent recommended interval:**  
            **{agent_start:.2f} – {agent_end:.2f}**

            **Interpretation:** {agent_interval["INTERPRETATION"]}

            **Relative screening score:** 
            {float(agent_interval["SCREENING_SCORE"]):.3f}

            The viewer has automatically centered the selected
            depth range on this screening interval. You can
            manually change the depth range above.
            """
        )

    if start_depth > end_depth:

        st.error(
            "Start Depth must be less than End Depth."
        )

        st.stop()

    # -----------------------------------------------------
    # AVAILABLE CURVES
    # -----------------------------------------------------

    numeric_columns = [
        column
        for column in df.select_dtypes(
            include="number"
        ).columns
        if column != depth_column
    ]

    if not numeric_columns:

        st.warning(
            "No numeric log curves are available for visualization."
        )
        st.stop()

    # Preferred conventional logs
    preferred_curves = [
        "GR",
        "RHOB",
        "NPHI",
        "PEFZ",
        "DT",
        "RT",
        "LLD",
        "HLLD",
        "ILD",
        "LLS",
        "MSFL",
        "CALI",
        "SP",
    ]

    default_curves = [
        curve
        for curve in preferred_curves
        if curve in numeric_columns
    ]

    if not default_curves:

        default_curves = numeric_columns[:4]

    selected_curves = st.multiselect(
        "Select Log Curves",
        numeric_columns,
        default=default_curves,
    )

    if not selected_curves:

        st.info(
            "Select at least one log curve."
        )
        st.stop()

    # -----------------------------------------------------
    # PLOT STYLE
    # -----------------------------------------------------

    col1, col2, col3 = st.columns(3)

    with col1:

        line_width = st.slider(
            "Line Width",
            min_value=1,
            max_value=5,
            value=2,
        )

    with col2:

        plot_height = st.slider(
            "Plot Height",
            min_value=600,
            max_value=1600,
            value=900,
            step=100,
        )

    with col3:

        show_grid = st.checkbox(
            "Show Grid",
            value=True,
        )

    # -----------------------------------------------------
    # DEPTH FILTER
    # -----------------------------------------------------

    plot_mask = (
        valid_depth
        & (depth >= start_depth)
        & (depth <= end_depth)
    )

    plot_df = df.loc[
        plot_mask
    ].copy()

    plot_depth = depth.loc[
        plot_mask
    ]

    if plot_df.empty:

        st.warning(
            "No data points exist within the selected depth interval."
        )
        st.stop()

    # -----------------------------------------------------
    # CURVE TRACK CLASSIFICATION
    # -----------------------------------------------------

    def classify_curve(curve):

        curve_upper = curve.upper()

        if any(
            key in curve_upper
            for key in [
                "GR",
                "CGR",
                "SGR",
            ]
        ):
            return "Gamma Ray"

        if any(
            key in curve_upper
            for key in [
                "RHOB",
                "RHO",
                "DENS",
            ]
        ):
            return "Density"

        if any(
            key in curve_upper
            for key in [
                "NPHI",
                "NEUT",
            ]
        ):
            return "Neutron"

        if any(
            key in curve_upper
            for key in [
                "RT",
                "RES",
                "LLD",
                "LLS",
                "ILD",
                "HLLD",
            ]
        ):
            return "Resistivity"

        if "DT" in curve_upper:
            return "Sonic"

        return "Other"

    # -----------------------------------------------------
    # TRACK GROUPING
    # -----------------------------------------------------

    grouped_curves = {}

    for curve in selected_curves:

        group = classify_curve(
            curve
        )

        if group not in grouped_curves:
            grouped_curves[group] = []

        grouped_curves[group].append(
            curve
        )

    # -----------------------------------------------------
    # TRACK ORDER
    # -----------------------------------------------------

    track_order = [
        "Gamma Ray",
        "Resistivity",
        "Density",
        "Neutron",
        "Sonic",
        "Other",
    ]

    active_tracks = [
        track
        for track in track_order
        if track in grouped_curves
    ]

    # -----------------------------------------------------
    # CREATE MULTI-TRACK FIGURE
    # -----------------------------------------------------

    fig = make_subplots(
        rows=1,
        cols=len(active_tracks),
        shared_yaxes=True,
        horizontal_spacing=0.025,
        subplot_titles=active_tracks,
    )

    for track_index, track in enumerate(
        active_tracks,
        start=1,
    ):

        for curve in grouped_curves[track]:

            values = pd.to_numeric(
                plot_df[curve],
                errors="coerce",
            )

            valid_curve = values.notna()

            # -------------------------------------------------
            # RESISTIVITY LOGARITHMIC SCALE
            # -------------------------------------------------

            fig.add_trace(
                go.Scatter(
                    x=values[valid_curve],
                    y=plot_depth[valid_curve],
                    mode="lines",
                    name=curve,
                    line=dict(
                        width=line_width,
                    ),
                    hovertemplate=(
                        f"{curve}: %{{x}}"
                        "<br>Depth: %{y:.2f}"
                        "<extra></extra>"
                    ),
                    showlegend=True,
                ),
                row=1,
                col=track_index,
            )

        # -----------------------------------------------------
        # AXIS CONFIGURATION
        # -----------------------------------------------------

        if track == "Resistivity":

            fig.update_xaxes(
                type="log",
                title_text="Resistivity",
                row=1,
                col=track_index,
            )

        elif track == "Gamma Ray":

            fig.update_xaxes(
                title_text="API",
                row=1,
                col=track_index,
            )

        elif track in [
            "Density",
        ]:

            fig.update_xaxes(
                title_text="g/cc",
                row=1,
                col=track_index,
            )

        elif track in [
            "Neutron",
        ]:

            fig.update_xaxes(
                title_text="v/v",
                row=1,
                col=track_index,
            )

        elif track == "Sonic":

            fig.update_xaxes(
                title_text="µs/ft",
                row=1,
                col=track_index,
            )

        else:

            fig.update_xaxes(
                title_text=track,
                row=1,
                col=track_index,
            )

        fig.update_xaxes(
            showgrid=show_grid,
            zeroline=False,
            row=1,
            col=track_index,
        )

    # -----------------------------------------------------
    # DEPTH AXIS
    # -----------------------------------------------------

    fig.update_yaxes(
        title_text=depth_column,
        autorange="reversed",
        showgrid=show_grid,
        zeroline=False,
    )

        # -----------------------------------------------------
    # GEOSCIENCE AGENT INTERVAL HIGHLIGHT
    # -----------------------------------------------------

    if agent_interval is not None:

        agent_start = float(
            agent_interval["START_DEPTH"]
        )

        agent_end = float(
            agent_interval["END_DEPTH"]
        )

        # Only show highlight if it overlaps the
        # currently selected depth window.
        if (
            agent_end >= start_depth
            and agent_start <= end_depth
        ):

            fig.add_hrect(
                y0=max(agent_start, start_depth),
                y1=min(agent_end, end_depth),
                fillcolor="rgba(255, 193, 7, 0.20)",
                line_width=2,
                line_dash="dash",
                annotation_text="🧠 Agent Screening Interval",
                annotation_position="top left",
                row="all",
                col="all",
            )

    fig.update_layout(
        height=plot_height,
        hovermode="closest",
        margin=dict(
            l=70,
            r=40,
            t=80,
            b=60,
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
        ),
    )

    # -----------------------------------------------------
    # DISPLAY
    # -----------------------------------------------------

    st.markdown(
        "### 📊 Well-Log Profile"
    )

    st.plotly_chart(
        fig,
        width="stretch",
    )

        # -----------------------------------------------------
    # AGENT INTERPRETATION
    # -----------------------------------------------------

    if agent_interval is not None:

        st.markdown(
            "### 🧠 Geoscience Agent Interpretation"
        )

        agent_start = float(
            agent_interval["START_DEPTH"]
        )

        agent_end = float(
            agent_interval["END_DEPTH"]
        )

        agent_score = float(
            agent_interval["SCREENING_SCORE"]
        )

        st.info(
            f"""
            **Screening interval:** {agent_start:.2f} – {agent_end:.2f}

            **Relative screening score:** {agent_score:.3f}

            **Interpretation:** 
            {agent_interval["INTERPRETATION"]}

            This interval was selected using deterministic,
            relative log-response criteria from the uploaded
            well. It should be treated as a screening candidate,
            not a confirmed reservoir or pay interval.
            """
        )

    # -----------------------------------------------------
    # SELECTED INTERVAL SUMMARY
    # -----------------------------------------------------

    st.markdown(
        "### 📋 Selected Interval"
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Start Depth",
        f"{start_depth:.2f}",
    )

    c2.metric(
        "End Depth",
        f"{end_depth:.2f}",
    )

    c3.metric(
        "Interval",
        f"{end_depth - start_depth:.2f}",
    )

    c4.metric(
        "Data Points",
        f"{len(plot_df):,}",
    )

    # -----------------------------------------------------
    # STATISTICS
    # -----------------------------------------------------

    st.markdown(
        "### 📐 Curve Statistics"
    )

    statistics = (
        plot_df[selected_curves]
        .apply(
            pd.to_numeric,
            errors="coerce",
        )
        .describe()
        .T
    )

    statistics = statistics[
        [
            "count",
            "mean",
            "std",
            "min",
            "25%",
            "50%",
            "75%",
            "max",
        ]
    ]

    st.dataframe(
        statistics,
        width="stretch",
    )

    # -----------------------------------------------------
    # DOWNLOAD SELECTED INTERVAL
    # -----------------------------------------------------

    export_columns = [
        depth_column
    ] + selected_curves

    export_df = plot_df[
        export_columns
    ].copy()

    csv_data = (
        export_df
        .to_csv(index=False)
        .encode("utf-8")
    )

    st.download_button(
        "📥 Download Selected Log Interval",
        data=csv_data,
        file_name=(
            "geoai_selected_log_interval.csv"
        ),
        mime="text/csv",
    )
elif page == "🧠 Geoscience Agent":

    st.markdown(
        """
        <div class="geoai-header">
            <h1>🧠 Geoscience Agent</h1>
            <p>
                Automated well-log screening and geoscience interpretation
                based on the available dataset.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    df = st.session_state.get("df")

    if df is None or df.empty:

        st.warning(
            "Please upload a CSV or LAS well-log dataset "
            "from the sidebar before running the Geoscience Agent."
        )

    else:

        st.success(
            f"Active dataset: {st.session_state.get('filename', 'Well Log')}"
        )

        # -------------------------------------------------
        # RUN GEOSCIENCE ANALYSIS
        # -------------------------------------------------

        analysis = run_geoscience_analysis(df)

        if analysis["status"] == "success":

            # =================================================
            # DATA OVERVIEW
            # =================================================

            st.markdown("## 📊 Well Data Overview")

            summary = analysis["data_summary"]

            col1, col2, col3, col4 = st.columns(4)

            with col1:
                st.metric(
                    "Samples",
                    f"{summary.get('rows', 0):,}"
                )

            with col2:
                st.metric(
                    "Logs / Columns",
                    summary.get("columns", 0)
                )

            with col3:
                st.metric(
                    "Missing Values",
                    f"{summary.get('missing_values', 0):,}"
                )

            with col4:
                st.metric(
                    "Duplicate Rows",
                    f"{summary.get('duplicate_rows', 0):,}"
                )

            # =================================================
            # DEPTH
            # =================================================

            if "depth_min" in summary:

                st.info(
                    f"**Depth interval:** "
                    f"{summary['depth_min']:.2f} – "
                    f"{summary['depth_max']:.2f} "
                    f"({summary.get('depth_column', 'DEPTH')})"
                )

            # =================================================
            # LOG AVAILABILITY
            # =================================================

            st.markdown("## 📚 Available Well Logs")

            available_logs = []

            for log_name, info in analysis["log_availability"].items():

                if info["available"]:

                    available_logs.append(
                        {
                            "Log": log_name,
                            "Valid Samples": info["valid_samples"],
                            "Missing (%)": round(
                                info["missing_percent"], 2
                            ),
                        }
                    )

            if available_logs:

                log_df = pd.DataFrame(available_logs)

                st.dataframe(
                    log_df,
                    use_container_width=True,
                    hide_index=True,
                    height=min(
                        400,
                        80 + len(log_df) * 40
                    ),
                )

            else:

                st.warning(
                    "No recognized standard well-log curves "
                    "were identified."
                )

            # =================================================
            # DATA QUALITY
            # =================================================

            st.markdown("## 🔍 Data Quality Assessment")

            if analysis["quality_flags"]:

                for flag in analysis["quality_flags"]:

                    st.warning(
                        f"⚠️ {flag}"
                    )

            else:

                st.success(
                    "No major automated data-quality flags "
                    "were identified."
                )

            # =================================================
            # LITHOLOGY
            # =================================================

            st.markdown("## 🪨 Lithology Interpretation")

            if analysis["lithology"]:

                for item in analysis["lithology"]:

                    if item.get("method") == "relative GR screening":

                        st.write(
                            "The agent uses a **relative Gamma Ray "
                            "screening approach** rather than applying "
                            "a universal geological cutoff."
                        )

                        c1, c2, c3 = st.columns(3)

                        with c1:
                            st.metric(
                                "Lower-GR Threshold",
                                f"{item['low_GR_threshold']:.2f}"
                            )

                        with c2:
                            st.metric(
                                "Higher-GR Threshold",
                                f"{item['high_GR_threshold']:.2f}"
                            )

                        with c3:
                            st.metric(
                                "Lower-GR Samples",
                                f"{item['lower_GR_fraction'] * 100:.1f}%"
                            )

            else:

                st.info(
                    "Lithology interpretation is limited because "
                    "Gamma Ray data are unavailable."
                )

            # =================================================
            # PETROPHYSICAL INTERPRETATION
            # =================================================

            st.markdown("## 🧮 Petrophysical Interpretation")

            if analysis["petrophysics"]:

                petro_df = pd.DataFrame(
                    analysis["petrophysics"]
                )

                st.table(
                    petro_df
                )

                st.caption(
                    "Note: NPHI is treated as a neutron-log response "
                    "unless a calculated porosity curve is explicitly "
                    "available in the dataset."
                )

            else:

                st.info(
                    "No recognized porosity or shale-volume "
                    "parameters were available for automated summary."
                )

            # =================================================
            # RESERVOIR SCREENING
            # =================================================

            st.markdown("## 🛢️ Reservoir Screening")

            if analysis["reservoir_intervals"]:

                for interval in analysis["reservoir_intervals"]:

                    st.info(
                        f"""
                        **Relative reservoir screening**

                        VSH threshold: `{interval['VSH_threshold']}`

                        PHI threshold: `{interval['PHI_threshold']}`

                        Samples meeting the relative screening criteria:
                        **{interval['sample_fraction'] * 100:.1f}%**
                        """
                    )

                st.caption(
                    "⚠️ This is a screening indicator only and must not "
                    "be interpreted as definitive pay, reserves, or "
                    "production prediction."
                )

            else:

                st.info(
                    "A combined VSH + PHI reservoir screen could not "
                    "be calculated from the available data."
                )

            # =================================================
            # INTERVAL-BASED GEOSCIENCE SCREENING
            # =================================================

            st.markdown(
                "## 📍 Interval-Based Geoscience Screening"
            )

            interval_result = identify_geoscience_intervals(
                df,
                bin_size=25
            )

            if interval_result["success"]:

                st.write(
                    f"""
                    The agent divided the well into approximately
                    **{interval_result['bin_size']} depth-unit intervals**
                    and ranked intervals using deterministic,
                    relative log-response criteria.
                    """
                )

                candidates = interval_result["candidate_intervals"]

                if not candidates.empty:

                    display_candidates = candidates.copy()

                    # Make screening score easier to read
                    if "SCREENING_SCORE" in display_candidates.columns:

                        display_candidates["SCREENING_SCORE"] = (
                            display_candidates["SCREENING_SCORE"]
                            .astype(float)
                            .round(3)
                        )

                    # Round numeric log values
                    for column in display_candidates.columns:

                        if column not in [
                            "INTERPRETATION"
                        ]:

                            if pd.api.types.is_numeric_dtype(
                                display_candidates[column]
                            ):

                                display_candidates[column] = (
                                    display_candidates[column]
                                    .round(3)
                                )

                    st.success(
                        f"Identified {len(candidates)} "
                        "relative screening candidate interval(s)."
                    )

                    st.dataframe(
                        display_candidates,
                        use_container_width=True,
                        hide_index=True,
                    )

                    st.caption(
                        "⚠️ These are relative screening candidates, "
                        "not confirmed reservoir or pay intervals."
                    )

                    # -----------------------------------------
                    # TOP INTERVAL
                    # -----------------------------------------

                    top = candidates.iloc[0]

                    st.markdown(
                        "### ⭐ Highest-Ranked Screening Interval"
                    )

                    top_start = float(
                        top["START_DEPTH"]
                    )

                    top_end = float(
                        top["END_DEPTH"]
                    )

                    top_score = float(
                        top["SCREENING_SCORE"]
                    )

                    st.info(
                        f"""
                        **Depth:** {top_start:.2f} – {top_end:.2f}

                        **Relative screening score:** {top_score:.3f}

                        **Interpretation:** {top["INTERPRETATION"]}
                        """
                    )

                else:

                    st.info(
                        "No lower-GR intervals met the automated "
                        "screening criteria."
                    )

            else:

                st.warning(
                    interval_result["message"]
                )

            # =================================================
            # KEY GEOLOGICAL FINDINGS
            # =================================================

            st.markdown("## 🔬 Key Geological Findings")

            for finding in analysis["findings"]:

                st.markdown(
                    f"- {finding}"
                )

            # Add interval-based finding
            if interval_result["success"]:

                candidates = interval_result[
                    "candidate_intervals"
                ]

                if not candidates.empty:

                    top = candidates.iloc[0]

                    st.markdown(
                        f"- The highest-ranked relative screening "
                        f"interval occurs at approximately "
                        f"**{float(top['START_DEPTH']):.2f}–"
                        f"{float(top['END_DEPTH']):.2f}** depth units."
                    )

            # =================================================
            # RECOMMENDATIONS
            # =================================================

            st.markdown("## 💡 Geoscience Recommendations")

            for recommendation in analysis["recommendations"]:

                st.markdown(
                    f"- {recommendation}"
                )

            if interval_result["success"]:

                candidates = interval_result[
                    "candidate_intervals"
                ]

                if not candidates.empty:

                    st.markdown(
                        "- Review the ranked intervals against "
                        "formation tops, lithology, core/cuttings and "
                        "other available well information."
                    )

            # =================================================
            # FINAL INTERPRETATION
            # =================================================

            st.markdown(
                "## 🧠 Integrated Geoscience Interpretation"
            )

            st.success(
                """
                The Geoscience Agent has completed a deterministic
                screening of the available well-log dataset.

                The interval-based screening identifies relative
                lower-GR intervals using the statistical behaviour
                of the uploaded well. RHOB, NPHI and other available
                curves are used only as supporting evidence.

                Where resistivity is unavailable, fluid and
                hydrocarbon-response interpretation remains limited.

                These results are screening indicators rather than
                definitive reservoir, pay, reserve or production
                predictions. Geological conclusions should be
                validated against formation context, core/cuttings
                information, regional geology and professional
                interpretation.
                """
            )

# =========================================================
# AI & ML
# =========================================================

elif page == "🤖 AI & ML":

    st.markdown(
        '<div class="section-title">🤖 AI & Machine Learning</div>',
        unsafe_allow_html=True,
    )

    if df is None:
        st.info(
            "Upload a CSV or LAS dataset first."
        )
        st.stop()

    # -----------------------------------------------------
    # GEOSCIENCE AGENT INTERVAL
    # -----------------------------------------------------

    agent_interval = None

    try:

        agent_result = identify_geoscience_intervals(
            df,
            bin_size=25
        )

        if agent_result["success"]:

            candidate_intervals = agent_result[
                "candidate_intervals"
            ]

            if not candidate_intervals.empty:

                agent_interval = candidate_intervals.iloc[0]

    except Exception:
        agent_interval = None

    st.markdown(
        """
        Train and compare machine-learning models for
        petrophysical-property prediction. The workflow supports
        Random Forest, Gradient Boosting, XGBoost and ANN/MLP.
        """
    )
    # -----------------------------------------------------
    # OPTIONAL XGBOOST
    # -----------------------------------------------------

    xgb_available = False

    try:
        from xgboost import XGBRegressor

        xgb_available = True

    except ImportError:
        XGBRegressor = None

    # -----------------------------------------------------
    # SCIKIT-LEARN IMPORTS
    # -----------------------------------------------------

    from sklearn.ensemble import (
        RandomForestRegressor,
        GradientBoostingRegressor,
    )

    from sklearn.neural_network import (
        MLPRegressor,
    )

    from sklearn.impute import SimpleImputer

    from sklearn.model_selection import (
        train_test_split,
    )

    from sklearn.pipeline import Pipeline

    from sklearn.preprocessing import (
        StandardScaler,
    )

    from sklearn.metrics import (
        r2_score,
        mean_squared_error,
        mean_absolute_error,
    )
    import numpy as np

    # -----------------------------------------------------
    # DATASET INFORMATION
    # -----------------------------------------------------

    st.markdown(
        "### 1️⃣ Dataset & Target"
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Rows",
        f"{len(df):,}",
    )

    c2.metric(
        "Columns",
        f"{len(df.columns):,}",
    )

    c3.metric(
        "Numeric Features",
        f"{len(df.select_dtypes(include='number').columns):,}",
    )

    # -----------------------------------------------------
    # TARGET DETECTION
    # -----------------------------------------------------

    numeric_columns = (
        df.select_dtypes(
            include="number"
        )
        .columns
        .tolist()
    )

    if not numeric_columns:

        st.error(
            "No numeric columns are available for machine learning."
        )
        st.stop()

    preferred_targets = [
        "PHI",
        "Phi",
        "PHIE",
        "POROSITY",
        "POR",
        "VSH",
        "SW",
    ]

    available_targets = [
        column
        for column in preferred_targets
        if column in numeric_columns
    ]

    default_target = (
        available_targets[0]
        if available_targets
        else numeric_columns[0]
    )

    target = st.selectbox(
        "🎯 Select Target Variable",
        numeric_columns,
        index=numeric_columns.index(
            default_target
        ),
    )

    # -----------------------------------------------------
    # FEATURE SELECTION
    # -----------------------------------------------------

    candidate_features = [
        column
        for column in numeric_columns
        if column != target
    ]

    preferred_features = [
        "GR",
        "RHOB",
        "NPHI",
        "PEFZ",
        "DT",
        "RT",
        "HLLD",
        "LLD",
        "ILD",
        "SP",
        "CALI",
    ]

    default_features = [
        column
        for column in preferred_features
        if column in candidate_features
    ]

    if not default_features:

        default_features = candidate_features[:5]

    selected_features = st.multiselect(
        "🧩 Select Input Log Features",
        candidate_features,
        default=default_features,
    )

    if not selected_features:

        st.warning(
            "Please select at least one input feature."
        )
        st.stop()

        # -----------------------------------------------------
    # ML AGENT - DATASET READINESS
    # -----------------------------------------------------

    ml_readiness = ml_agent.evaluate_readiness(
        df=df,
        target=target,
        features=selected_features,
    )

    with st.expander(
        "🧠 ML Agent — Dataset Readiness",
        expanded=True,
    ):

        st.markdown(ml_readiness)

        st.caption(
            "The ML Agent performs deterministic readiness "
            "checks using the currently selected target and "
            "input curves. It does not modify the dataset."
        )

    # -----------------------------------------------------
    # TRAINING SETTINGS
    # -----------------------------------------------------

    st.markdown(
        "### ⚙️ Training Configuration"
    )

    c1, c2, c3 = st.columns(3)

    with c1:

        test_size = st.slider(
            "Test Data (%)",
            min_value=10,
            max_value=40,
            value=20,
            step=5,
        )

    with c2:

        random_state = st.number_input(
            "Random Seed",
            min_value=0,
            max_value=99999,
            value=42,
            step=1,
        )

    with c3:

        missing_strategy = st.selectbox(
            "Missing Values",
            [
                "Median Imputation",
                "Mean Imputation",
            ],
        )

    # -----------------------------------------------------
    # MODEL SELECTION
    # -----------------------------------------------------

    st.markdown(
        "### 2️⃣ Machine-Learning Models"
    )

    available_models = [
        "Random Forest",
        "Gradient Boosting",
        "ANN / MLP",
    ]

    if xgb_available:

        available_models.insert(
            2,
            "XGBoost",
        )

    else:

        st.info(
            "XGBoost is not installed. "
            "Random Forest, Gradient Boosting and ANN/MLP "
            "remain available."
        )

    selected_models = st.multiselect(
        "Select Models",
        available_models,
        default=available_models,
    )

    if not selected_models:

        st.warning(
            "Select at least one machine-learning model."
        )
        st.stop()

    # -----------------------------------------------------
    # MODEL PARAMETERS
    # -----------------------------------------------------

    with st.expander(
        "🔧 Advanced Model Parameters",
        expanded=False,
    ):

        c1, c2 = st.columns(2)

        with c1:

            rf_estimators = st.slider(
                "Random Forest Trees",
                50,
                500,
                200,
                50,
            )

            rf_depth = st.slider(
                "Random Forest Max Depth",
                2,
                50,
                20,
            )

            gbdt_estimators = st.slider(
                "GBDT Estimators",
                50,
                500,
                200,
                50,
            )

            gbdt_depth = st.slider(
                "GBDT Max Depth",
                1,
                10,
                3,
            )

        with c2:

            mlp_hidden = st.selectbox(
                "ANN Hidden Layer",
                [
                    "64",
                    "100",
                    "128,64",
                    "128,64,32",
                    "256,128,64",
                ],
                index=2,
            )

            mlp_max_iter = st.slider(
                "ANN Maximum Iterations",
                200,
                2000,
                500,
                100,
            )

            learning_rate = st.selectbox(
                "ANN Learning Rate",
                [
                    "constant",
                    "adaptive",
                ],
            )

            xgb_estimators = st.slider(
                "XGBoost Trees",
                50,
                500,
                200,
                50,
            )

    # -----------------------------------------------------
    # PREPARE DATA
    # -----------------------------------------------------

    ml_df = df[
        selected_features + [target]
    ].copy()

    # Convert everything to numeric
    for column in ml_df.columns:

        ml_df[column] = pd.to_numeric(
            ml_df[column],
            errors="coerce",
        )

    # Remove rows where target is missing
    ml_df = ml_df.dropna(
        subset=[target]
    )

    if len(ml_df) < 20:

        st.error(
            "Not enough valid target observations for machine learning."
        )
        st.stop()

    X = ml_df[
        selected_features
    ]

    y = ml_df[
        target
    ]

        # -----------------------------------------------------
    # TRAIN / TEST SPLIT
    # -----------------------------------------------------

    sample_indices = np.arange(
        len(X)
    )

    (
        X_train,
        X_test,
        y_train,
        y_test,
        train_indices,
        test_indices,
    ) = train_test_split(
        X,
        y,
        sample_indices,
        test_size=test_size / 100,
        random_state=int(
            random_state
        ),
    )

    # -----------------------------------------------------
    # IMPUTATION
    # -----------------------------------------------------

    strategy = (
        "median"
        if missing_strategy
        == "Median Imputation"
        else "mean"
    )

    imputer = SimpleImputer(
        strategy=strategy
    )

    X_train_imputed = pd.DataFrame(
        imputer.fit_transform(
            X_train
        ),
        columns=selected_features,
        index=X_train.index,
    )

    X_test_imputed = pd.DataFrame(
        imputer.transform(
            X_test
        ),
        columns=selected_features,
        index=X_test.index,
    )

    # -----------------------------------------------------
    # BUILD MODELS
    # -----------------------------------------------------

    models = {}

    if "Random Forest" in selected_models:

        models["Random Forest"] = (
            RandomForestRegressor(
                n_estimators=rf_estimators,
                max_depth=rf_depth,
                random_state=int(
                    random_state
                ),
                n_jobs=-1,
            )
        )

    if "Gradient Boosting" in selected_models:

        models["Gradient Boosting"] = (
            GradientBoostingRegressor(
                n_estimators=gbdt_estimators,
                max_depth=gbdt_depth,
                random_state=int(
                    random_state
                ),
            )
        )

    if (
        "XGBoost" in selected_models
        and xgb_available
    ):

        models["XGBoost"] = (
            XGBRegressor(
                n_estimators=xgb_estimators,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                objective="reg:squarederror",
                random_state=int(
                    random_state
                ),
                n_jobs=-1,
            )
        )

    if "ANN / MLP" in selected_models:

        hidden_layers = tuple(
            int(value)
            for value in mlp_hidden.split(",")
        )

        models["ANN / MLP"] = Pipeline(
            [
                (
                    "scaler",
                    StandardScaler(),
                ),
                (
                    "mlp",
                    MLPRegressor(
                        hidden_layer_sizes=hidden_layers,
                        max_iter=mlp_max_iter,
                        learning_rate=learning_rate,
                        early_stopping=True,
                        validation_fraction=0.1,
                        random_state=int(
                            random_state
                        ),
                    ),
                ),
            ]
        )

    # -----------------------------------------------------
    # TRAIN MODELS
    # -----------------------------------------------------

    st.markdown(
        "### 🚀 Train Models"
    )

    train_button = st.button(
        "▶️ Train Selected Models",
        type="primary",
    )

    if train_button:

        results = []
        predictions = {}
        trained_models = {}

        progress = st.progress(0)

        for index, (
            model_name,
            model,
        ) in enumerate(
            models.items()
        ):

            with st.spinner(
                f"Training {model_name}..."
            ):

                model.fit(
                    X_train_imputed,
                    y_train,
                )

                y_pred = model.predict(
                    X_test_imputed
                )

                r2 = r2_score(
                    y_test,
                    y_pred,
                )

                rmse = np.sqrt(
                    mean_squared_error(
                        y_test,
                        y_pred,
                    )
                )

                mae = mean_absolute_error(
                    y_test,
                    y_pred,
                )

                results.append(
                    {
                        "Model": model_name,
                        "R²": r2,
                        "RMSE": rmse,
                        "MAE": mae,
                    }
                )

                predictions[
                    model_name
                ] = y_pred

                trained_models[
                    model_name
                ] = model

            progress.progress(
                (index + 1)
                / len(models)
            )

        # -------------------------------------------------
        # SAVE RESULTS IN SESSION STATE
        # -------------------------------------------------

        st.session_state.ml_results = (
            pd.DataFrame(results)
            .sort_values(
                "R²",
                ascending=False,
            )
            .reset_index(drop=True)
        )

        st.session_state.ml_predictions = (
            predictions
        )

        st.session_state.ml_models = (
            trained_models
        )

        st.session_state.ml_X_train = (
            X_train_imputed
        )
            
        st.session_state.ml_y_train = (
            y_train
        )
        
        st.session_state.ml_X_test = (
            X_test_imputed
        )
        
        st.session_state.ml_y_test = (
            y_test
        )
        
        st.session_state.ml_test_indices = (
            test_indices
        )

        st.session_state.ml_features = (
            selected_features
        )

        st.session_state.ml_target = (
            target
        )

        st.session_state.ml_imputer = (
            imputer
        )

        st.success(
            "All selected models have been trained successfully."
        )

    # -----------------------------------------------------
    # RESULTS
    # -----------------------------------------------------

    if (
        "ml_results"
        not in st.session_state
    ):

        st.info(
            "Configure the dataset and click "
            "**Train Selected Models** to begin."
        )
        st.stop()

    results_df = (
        st.session_state.ml_results
    )

        # -----------------------------------------------------
    # ML AGENT - MODEL DIAGNOSTICS
    # -----------------------------------------------------

    ml_diagnostic = ml_agent.diagnose_model_performance(
        results_df
    )

    with st.expander(
        "🧠 ML Agent — Model Performance Diagnosis",
        expanded=True,
    ):

        st.markdown(ml_diagnostic)

        st.caption(
            "The ML Agent interprets the supplied model "
            "metrics. It does not alter or recalculate "
            "the model results."
        )

    st.markdown(
        "### 3️⃣ Model Evaluation"
    )

    # -----------------------------------------------------
    # PROFESSIONAL MODEL COMPARISON
    # -----------------------------------------------------

    st.markdown(
        "### 📊 Model Performance Comparison"
    )

    comparison_df = results_df.copy()

    # Round numerical metrics for a clean presentation
    metric_columns = [
        column
        for column in [
            "R²",
            "RMSE",
            "MAE",
        ]
        if column in comparison_df.columns
    ]

    for column in metric_columns:
        comparison_df[column] = (
            pd.to_numeric(
                comparison_df[column],
                errors="coerce",
            )
            .round(4)
        )

    st.dataframe(
        comparison_df,
        width="stretch",
        hide_index=True,
    )

    # -----------------------------------------------------
    # PERFORMANCE SUMMARY
    # -----------------------------------------------------

    st.markdown(
        "### 📌 Performance Summary"
    )

    summary_columns = st.columns(3)

    # Highest R²
    if "R²" in comparison_df.columns:
        best_r2_model = comparison_df.loc[
            comparison_df["R²"].idxmax()
        ]

        with summary_columns[0]:
            st.metric(
                "Highest R²",
                f"{best_r2_model['R²']:.4f}",
                best_r2_model["Model"],
            )

    # Lowest RMSE
    if "RMSE" in comparison_df.columns:
        best_rmse_model = comparison_df.loc[
            comparison_df["RMSE"].idxmin()
        ]

        with summary_columns[1]:
            st.metric(
                "Lowest RMSE",
                f"{best_rmse_model['RMSE']:.4f}",
                best_rmse_model["Model"],
            )

    # Lowest MAE
    if "MAE" in comparison_df.columns:
        best_mae_model = comparison_df.loc[
            comparison_df["MAE"].idxmin()
        ]

        with summary_columns[2]:
            st.metric(
                "Lowest MAE",
                f"{best_mae_model['MAE']:.4f}",
                best_mae_model["Model"],
            )

    # -----------------------------------------------------
    # METRIC INTERPRETATION
    # -----------------------------------------------------

    st.info(
        "R² indicates the proportion of target variability "
        "explained by the model. Lower RMSE and MAE indicate "
        "smaller prediction errors. These metrics should be "
        "interpreted together with the validation strategy "
        "and geological context."
    )

    # -----------------------------------------------------
    # BEST MODEL SUMMARY
    # -----------------------------------------------------

    best_model_name = (
        results_df.iloc[0]["Model"]
    )

    best_r2 = (
        results_df.iloc[0]["R²"]
    )

    best_rmse = (
        results_df.iloc[0]["RMSE"]
    )

    best_mae = (
        results_df.iloc[0]["MAE"]
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Top R²",
        f"{best_r2:.4f}",
    )

    c2.metric(
        "Top RMSE",
        f"{best_rmse:.4f}",
    )

    c3.metric(
        "Top MAE",
        f"{best_mae:.4f}",
    )

    st.caption(
        f"Highest R² in this run: {best_model_name}. "
        "This is a model metric for the selected train/test split, "
        "not a generalization guarantee."
    )

        # -----------------------------------------------------
    # MODEL DIAGNOSTICS
    # -----------------------------------------------------

    st.markdown(
        "### 📈 Model Diagnostics"
    )

    selected_eval_model = st.selectbox(
        "Select Model for Evaluation",
        results_df["Model"].tolist(),
        key="evaluation_model",
    )

    y_test = (
        st.session_state.ml_y_test
    )

    y_pred = (
        st.session_state.ml_predictions[
            selected_eval_model
        ]
    )

    # Convert to NumPy arrays
    y_actual = np.asarray(
        y_test,
        dtype=float,
    )

    y_prediction = np.asarray(
        y_pred,
        dtype=float,
    )

    # Residuals
    residuals = (
        y_actual
        - y_prediction
    )

    # Absolute prediction error
    absolute_error = np.abs(
        residuals
    )

        # -----------------------------------------------------
    # ML AGENT - RESIDUAL DIAGNOSTICS
    # -----------------------------------------------------

    ml_residual_diagnostic = ml_agent.diagnose_residuals(
        y_actual,
        y_prediction,
    )

    with st.expander(
        "🧠 ML Agent — Residual Diagnosis",
        expanded=False,
    ):

        st.markdown(
            ml_residual_diagnostic
        )

    # -----------------------------------------------------
    # ACTUAL VS PREDICTED
    # -----------------------------------------------------

    st.markdown(
        "#### 🎯 Actual vs Predicted"
    )

    fig_actual = go.Figure()

    fig_actual.add_trace(
        go.Scatter(
            x=y_actual,
            y=y_prediction,
            mode="markers",
            name="Predictions",
            marker=dict(
                size=5,
            ),
            hovertemplate=(
                "Actual: %{x:.4f}"
                "<br>Predicted: %{y:.4f}"
                "<extra></extra>"
            ),
        )
    )

    min_value = min(
        float(np.min(y_actual)),
        float(np.min(y_prediction)),
    )

    max_value = max(
        float(np.max(y_actual)),
        float(np.max(y_prediction)),
    )

    fig_actual.add_trace(
        go.Scatter(
            x=[
                min_value,
                max_value,
            ],
            y=[
                min_value,
                max_value,
            ],
            mode="lines",
            name="Ideal 1:1",
        )
    )

    fig_actual.update_layout(
        xaxis_title=f"Actual {target}",
        yaxis_title=f"Predicted {target}",
        height=550,
    )

    st.plotly_chart(
        fig_actual,
        width="stretch",
    )

    # -----------------------------------------------------
    # RESIDUAL VS PREDICTED
    # -----------------------------------------------------

    st.markdown(
        "#### 📉 Residual vs Predicted"
    )

    fig_residual = go.Figure()

    fig_residual.add_trace(
        go.Scatter(
            x=y_prediction,
            y=residuals,
            mode="markers",
            name="Residuals",
            marker=dict(
                size=5,
            ),
            hovertemplate=(
                "Predicted: %{x:.4f}"
                "<br>Residual: %{y:.4f}"
                "<extra></extra>"
            ),
        )
    )

    fig_residual.add_hline(
        y=0,
        line_dash="dash",
    )

    fig_residual.update_layout(
        xaxis_title=f"Predicted {target}",
        yaxis_title="Residual",
        height=500,
    )

    st.plotly_chart(
        fig_residual,
        width="stretch",
    )

    # -----------------------------------------------------
    # RESIDUAL DISTRIBUTION
    # -----------------------------------------------------

    st.markdown(
        "#### 📊 Residual Distribution"
    )

    fig_distribution = go.Figure()

    fig_distribution.add_trace(
        go.Histogram(
            x=residuals,
            nbinsx=40,
            name="Residuals",
        )
    )

    fig_distribution.add_vline(
        x=0,
        line_dash="dash",
    )

    fig_distribution.update_layout(
        xaxis_title="Residual",
        yaxis_title="Frequency",
        height=450,
    )

    st.plotly_chart(
        fig_distribution,
        width="stretch",
    )

    # -----------------------------------------------------
    # ERROR SUMMARY
    # -----------------------------------------------------

    diagnostic_columns = st.columns(3)

    with diagnostic_columns[0]:
        st.metric(
            "Mean Residual",
            f"{np.mean(residuals):.4f}",
        )

    with diagnostic_columns[1]:
        st.metric(
            "Mean Absolute Error",
            f"{np.mean(absolute_error):.4f}",
        )

    with diagnostic_columns[2]:
        st.metric(
            "Maximum Absolute Error",
            f"{np.max(absolute_error):.4f}",
        )

    # -----------------------------------------------------
    # ERROR INTERPRETATION
    # -----------------------------------------------------

    st.info(
        "Residuals represent Actual − Predicted values. "
        "A well-behaved regression model generally shows "
        "residuals distributed around zero without strong "
        "systematic patterns. The diagnostic plots should "
        "be interpreted together with the validation design "
        "and geological characteristics of the dataset."
    )

    # -----------------------------------------------------
    # DEPTH-WISE PREDICTION ERROR
    # -----------------------------------------------------

    st.markdown(
        "#### 🕳️ Depth-wise Prediction Error"
    )

    test_indices = (
        st.session_state.get(
            "ml_test_indices"
        )
    )

    if test_indices is not None:

        depth_column = None

        for candidate in [
            "DEPTH",
            "DEPT",
            "Depth",
            "depth",
            "MD",
            "TVD",
            "TVDSS",
        ]:

            if candidate in df.columns:
                depth_column = candidate
                break

        if depth_column is not None:

            depth_values = pd.to_numeric(
                df.iloc[
                    test_indices
                ][depth_column],
                errors="coerce",
            ).to_numpy()

            valid_depth = (
                np.isfinite(depth_values)
                & np.isfinite(residuals)
            )

            depth_values = (
                depth_values[
                    valid_depth
                ]
            )

            depth_residuals = (
                residuals[
                    valid_depth
                ]
            )

            depth_absolute_error = np.abs(
                depth_residuals
            )

            # ---------------------------------------------
            # ERROR VS DEPTH
            # ---------------------------------------------

            fig_depth_error = go.Figure()

            fig_depth_error.add_trace(
                go.Scatter(
                    x=depth_absolute_error,
                    y=depth_values,
                    mode="markers",
                    name="Absolute Error",
                    marker=dict(
                        size=5,
                    ),
                    hovertemplate=(
                        "Depth: %{y:.2f}"
                        "<br>Absolute Error: %{x:.4f}"
                        "<extra></extra>"
                    ),
                )
            )

            fig_depth_error.update_layout(
                xaxis_title=(
                    f"Absolute Prediction Error ({target})"
                ),
                yaxis_title="Depth",
                height=650,
            )

            fig_depth_error.update_yaxes(
                autorange="reversed"
            )

            st.plotly_chart(
                fig_depth_error,
                width="stretch",
            )

            # ---------------------------------------------
            # DEPTH ERROR STATISTICS
            # ---------------------------------------------

            depth_error_df = pd.DataFrame(
                {
                    "Depth": depth_values,
                    "Residual": depth_residuals,
                    "Absolute Error": (
                        depth_absolute_error
                    ),
                }
            )

            st.markdown(
                "#### 📋 Depth-wise Error Statistics"
            )

            st.dataframe(
                depth_error_df.describe().round(4),
                width="stretch",
            )

            # ---------------------------------------------
            # HIGH-ERROR INTERVALS
            # ---------------------------------------------

            error_threshold = float(
                np.quantile(
                    depth_absolute_error,
                    0.90,
                )
            )

            high_error_df = (
                depth_error_df[
                    depth_error_df[
                        "Absolute Error"
                    ]
                    >= error_threshold
                ]
                .sort_values(
                    "Absolute Error",
                    ascending=False,
                )
            )

            st.markdown(
                "#### 🚨 High-Error Test Points"
            )

            st.caption(
                "Points shown below fall within the highest "
                "10% of absolute prediction errors for the "
                "selected evaluation model."
            )

            st.dataframe(
                high_error_df.head(100),
                width="stretch",
                hide_index=True,
            )

        else:

            st.warning(
                "No recognized depth column was found "
                "for depth-wise error analysis."
            )

    else:

        st.info(
            "Retrain the selected model to enable "
            "depth-wise error analysis."
        )

    # -----------------------------------------------------
    # RESIDUAL ANALYSIS
    # -----------------------------------------------------

    st.markdown(
        "### 📉 Residual Analysis"
    )

    residuals = (
        y_test.to_numpy()
        - np.asarray(y_pred)
    )

    fig_residual = go.Figure()

    fig_residual.add_trace(
        go.Scatter(
            x=y_pred,
            y=residuals,
            mode="markers",
            name="Residuals",
            marker=dict(
                size=5,
            ),
            hovertemplate=(
                "Predicted: %{x:.4f}"
                "<br>Residual: %{y:.4f}"
                "<extra></extra>"
            ),
        )
    )

    fig_residual.add_hline(
        y=0,
        line_width=2,
    )

    fig_residual.update_layout(
        xaxis_title=f"Predicted {target}",
        yaxis_title="Residual",
        height=500,
    )

    st.plotly_chart(
        fig_residual,
        width="stretch",
    )

       # -----------------------------------------------------
    # EXPLAINABLE AI — FEATURE IMPORTANCE
    # -----------------------------------------------------

    st.markdown(
        "### 🔍 Explainable AI — Feature Importance"
    )

    st.caption(
        "Feature importance shows the relative contribution "
        "of each input well-log curve to the selected "
        "tree-based model."
    )

    tree_models = [
        model
        for model in results_df["Model"]
        if model in [
            "Random Forest",
            "Gradient Boosting",
            "XGBoost",
        ]
    ]

    if tree_models:

        importance_model = st.selectbox(
            "Select Model for Explainability",
            tree_models,
            key="importance_model",
        )

        if importance_model:

            trained_model = (
                st.session_state.ml_models[
                    importance_model
                ]
            )

            if hasattr(
                trained_model,
                "feature_importances_",
            ):

                importance = pd.DataFrame(
                    {
                        "Feature": (
                            st.session_state.ml_features
                        ),
                        "Importance": (
                            trained_model
                            .feature_importances_
                        ),
                    }
                )

                # Sort from most to least important
                importance = (
                    importance
                    .sort_values(
                        "Importance",
                        ascending=False,
                    )
                    .reset_index(
                        drop=True
                    )
                )

                                # -------------------------------------------------
                # ML AGENT - FEATURE IMPORTANCE INTERPRETATION
                # -------------------------------------------------

                ml_feature_diagnostic = (
                ml_agent.interpret_feature_importance(
                        importance[
                            [
                                "Feature",
                                "Importance",
                            ]
                        ]
                    )
                )

                with st.expander(
                    "🧠 ML Agent — Feature Interpretation",
                    expanded=False,
                ):

                    st.markdown(
                        ml_feature_diagnostic
                    )

                # Calculate percentage contribution
                total_importance = (
                    importance[
                        "Importance"
                    ].sum()
                )

                if total_importance > 0:

                    importance[
                        "Contribution (%)"
                    ] = (
                        importance[
                            "Importance"
                        ]
                        / total_importance
                        * 100
                    )

                else:

                    importance[
                        "Contribution (%)"
                    ] = 0.0

                # -------------------------------------------------
                # TOP FEATURE
                # -------------------------------------------------

                top_feature = (
                    importance.iloc[0]
                )

                metric_columns = st.columns(3)

                with metric_columns[0]:

                    st.metric(
                        "Most Influential Curve",
                        str(
                            top_feature[
                                "Feature"
                            ]
                        ),
                    )

                with metric_columns[1]:

                    st.metric(
                        "Importance",
                        f"{top_feature['Importance']:.4f}",
                    )

                with metric_columns[2]:

                    st.metric(
                        "Contribution",
                        f"{top_feature['Contribution (%)']:.2f}%",
                    )

                # -------------------------------------------------
                # IMPORTANCE TABLE
                # -------------------------------------------------

                st.markdown(
                    "#### 📋 Feature Importance Ranking"
                )

                display_importance = (
                    importance.copy()
                )

                display_importance[
                    "Importance"
                ] = display_importance[
                    "Importance"
                ].round(4)

                display_importance[
                    "Contribution (%)"
                ] = display_importance[
                    "Contribution (%)"
                ].round(2)

                st.dataframe(
                    display_importance,
                    width="stretch",
                    hide_index=True,
                )

                # -------------------------------------------------
                # IMPORTANCE CHART
                # -------------------------------------------------

                st.markdown(
                    "#### 📊 Relative Feature Contribution"
                )

                chart_importance = (
                    importance
                    .sort_values(
                        "Importance",
                        ascending=True,
                    )
                )

                fig_importance = go.Figure()

                fig_importance.add_trace(
                    go.Bar(
                        x=chart_importance[
                            "Importance"
                        ],
                        y=chart_importance[
                            "Feature"
                        ],
                        orientation="h",
                        text=(
                            chart_importance[
                                "Contribution (%)"
                            ]
                            .round(1)
                            .astype(str)
                            + "%"
                        ),
                        textposition="auto",
                        hovertemplate=(
                            "Feature: %{y}"
                            "<br>Importance: %{x:.4f}"
                            "<br>Contribution: %{text}"
                            "<extra></extra>"
                        ),
                    )
                )

                fig_importance.update_layout(
                    height=max(
                        400,
                        len(
                            importance
                        ) * 55,
                    ),
                    xaxis_title=(
                        "Model Feature Importance"
                    ),
                    yaxis_title="Well-log Curve",
                )

                st.plotly_chart(
                    fig_importance,
                    width="stretch",
                )

                # -------------------------------------------------
                # AUTOMATED INTERPRETATION
                # -------------------------------------------------

                top_n = min(
                    3,
                    len(importance),
                )

                top_features = (
                    importance.head(
                        top_n
                    )["Feature"]
                    .tolist()
                )

                st.markdown(
                    "#### 🧠 Automated Interpretation"
                )

                if len(top_features) == 1:

                    interpretation = (
                        f"The model identifies "
                        f"**{top_features[0]}** as the "
                        "most influential input curve."
                    )

                elif len(top_features) == 2:

                    interpretation = (
                        f"The model identifies "
                        f"**{top_features[0]}** and "
                        f"**{top_features[1]}** as the "
                        "two most influential input curves."
                    )

                else:

                    interpretation = (
                        f"The three most influential input "
                        f"curves are **{top_features[0]}**, "
                        f"**{top_features[1]}**, and "
                        f"**{top_features[2]}**."
                    )

                st.info(
                    interpretation
                    + " Feature importance represents "
                    "model-specific predictive contribution "
                    "and should not automatically be interpreted "
                    "as a causal geological relationship."
                )

            else:

                st.warning(
                    "The selected model does not expose "
                    "native feature importance."
                )

    else:

        st.info(
            "Train Random Forest, Gradient Boosting, or "
            "XGBoost to enable feature importance analysis."
        )

    # -----------------------------------------------------
    # PERMUTATION IMPORTANCE
    # -----------------------------------------------------

    st.markdown(
        "### 🧪 Permutation Importance"
    )

    st.caption(
        "Permutation importance measures how much model "
        "performance changes when an individual input "
        "feature is randomly shuffled."
    )

    permutation_model = st.selectbox(
        "Select Model for Permutation Analysis",
        results_df["Model"].tolist(),
        key="permutation_model",
    )

    if permutation_model:

        trained_model = (
            st.session_state.ml_models[
                permutation_model
            ]
        )

        X_test_perm = (
            st.session_state.ml_X_test
        )

        y_test_perm = (
            st.session_state.ml_y_test
        )

        try:

            from sklearn.inspection import (
                permutation_importance
            )

            permutation_result = (
                permutation_importance(
                    trained_model,
                    X_test_perm,
                    y_test_perm,
                    n_repeats=10,
                    random_state=42,
                    scoring="r2",
                    n_jobs=-1,
                )
            )

            permutation_df = pd.DataFrame(
                {
                    "Feature": (
                        st.session_state.ml_features
                    ),
                    "Mean Importance": (
                        permutation_result
                        .importances_mean
                    ),
                    "Std. Deviation": (
                        permutation_result
                        .importances_std
                    ),
                }
            ).sort_values(
                "Mean Importance",
                ascending=False,
            ).reset_index(
                drop=True
            )

            # -------------------------------------------------
            # NORMALIZED CONTRIBUTION
            # -------------------------------------------------

            positive_importance = (
                permutation_df[
                    "Mean Importance"
                ].clip(
                    lower=0
                )
            )

            total_permutation = (
                positive_importance.sum()
            )

            if total_permutation > 0:

                permutation_df[
                    "Contribution (%)"
                ] = (
                    positive_importance
                    / total_permutation
                    * 100
                )

            else:

                permutation_df[
                    "Contribution (%)"
                ] = 0.0

            # -------------------------------------------------
            # TABLE
            # -------------------------------------------------

            st.markdown(
                "#### 📋 Permutation Importance Ranking"
            )

            display_permutation = (
                permutation_df.copy()
            )

            display_permutation[
                "Mean Importance"
            ] = (
                display_permutation[
                    "Mean Importance"
                ].round(4)
            )

            display_permutation[
                "Std. Deviation"
            ] = (
                display_permutation[
                    "Std. Deviation"
                ].round(4)
            )

            display_permutation[
                "Contribution (%)"
            ] = (
                display_permutation[
                    "Contribution (%)"
                ].round(2)
            )

            st.dataframe(
                display_permutation,
                width="stretch",
                hide_index=True,
            )

            # -------------------------------------------------
            # CHART
            # -------------------------------------------------

            chart_permutation = (
                permutation_df
                .sort_values(
                    "Mean Importance",
                    ascending=True,
                )
            )

            fig_permutation = go.Figure()

            fig_permutation.add_trace(
                go.Bar(
                    x=chart_permutation[
                        "Mean Importance"
                    ],
                    y=chart_permutation[
                        "Feature"
                    ],
                    orientation="h",
                    error_x=dict(
                        type="data",
                        array=chart_permutation[
                            "Std. Deviation"
                        ],
                    ),
                    hovertemplate=(
                        "Feature: %{y}"
                        "<br>Mean Importance: %{x:.4f}"
                        "<extra></extra>"
                    ),
                )
            )

            fig_permutation.update_layout(
                height=max(
                    400,
                    len(
                        permutation_df
                    ) * 55,
                ),
                xaxis_title=(
                    "Permutation Importance (R² decrease)"
                ),
                yaxis_title="Well-log Curve",
            )

            st.plotly_chart(
                fig_permutation,
                width="stretch",
            )

            # -------------------------------------------------
            # TOP FEATURE
            # -------------------------------------------------

            top_permutation = (
                permutation_df.iloc[0]
            )

            st.metric(
                "Most Important Feature",
                str(
                    top_permutation[
                        "Feature"
                    ]
                ),
                f"{top_permutation['Mean Importance']:.4f}",
            )

            st.info(
                "Higher permutation importance indicates "
                "that shuffling the feature causes a larger "
                "decrease in model performance. Importance "
                "can be affected by correlations between "
                "well-log curves, so it should be interpreted "
                "alongside the geological and petrophysical "
                "context."
            )

        except Exception as permutation_error:

            st.warning(
                "Permutation importance could not be "
                "calculated for the selected model."
            )

            st.caption(
                str(
                    permutation_error
                )
            )

    # -----------------------------------------------------
    # HYPERPARAMETER OPTIMIZATION
    # -----------------------------------------------------

    st.markdown(
        "### 🔧 Hyperparameter Optimization"
    )

    st.caption(
        "Randomized Search with cross-validation is used "
        "to identify improved hyperparameter combinations "
        "using the training dataset only."
    )

    tuning_models = [
        model
        for model in results_df["Model"].tolist()
        if model in [
            "Random Forest",
            "Gradient Boosting",
            "XGBoost",
        ]
    ]

    if tuning_models:

        tuning_model = st.selectbox(
            "Select Model for Hyperparameter Tuning",
            tuning_models,
            key="tuning_model",
        )

        tuning_folds = st.slider(
            "Cross-Validation Folds",
            min_value=2,
            max_value=5,
            value=3,
            step=1,
            key="tuning_folds",
        )

        tuning_iterations = st.slider(
            "Randomized Search Iterations",
            min_value=5,
            max_value=50,
            value=15,
            step=5,
            key="tuning_iterations",
        )

        tuning_seed = st.number_input(
            "Tuning Random Seed",
            min_value=0,
            max_value=9999,
            value=42,
            step=1,
            key="tuning_seed",
        )

        run_tuning = st.button(
            "🚀 Run Hyperparameter Optimization",
            key="run_hyperparameter_tuning",
            use_container_width=True,
        )

        if run_tuning:

            from sklearn.model_selection import (
                RandomizedSearchCV
            )

            X_train_tune = (
                st.session_state.ml_X_train
            )

            y_train_tune = (
                st.session_state.ml_y_train
            )

            if (
                X_train_tune is None
                or y_train_tune is None
            ):

                st.warning(
                    "Training data are not available. "
                    "Please retrain the models first."
                )

            else:

                if tuning_model == "Random Forest":

                    from sklearn.ensemble import (
                        RandomForestRegressor
                    )

                    tuning_estimator = (
                        RandomForestRegressor(
                            random_state=int(
                                tuning_seed
                            ),
                            n_jobs=-1,
                        )
                    )

                    tuning_parameters = {
                        "n_estimators": [
                            100,
                            200,
                            300,
                            400,
                            500,
                        ],
                        "max_depth": [
                            None,
                            5,
                            10,
                            15,
                            20,
                            30,
                        ],
                        "min_samples_split": [
                            2,
                            5,
                            10,
                        ],
                        "min_samples_leaf": [
                            1,
                            2,
                            4,
                        ],
                        "max_features": [
                            "sqrt",
                            "log2",
                            1.0,
                        ],
                    }

                elif tuning_model == "Gradient Boosting":

                    from sklearn.ensemble import (
                        GradientBoostingRegressor
                    )

                    tuning_estimator = (
                        GradientBoostingRegressor(
                            random_state=int(
                                tuning_seed
                            )
                        )
                    )

                    tuning_parameters = {
                        "n_estimators": [
                            50,
                            100,
                            150,
                            200,
                            300,
                            400,
                        ],
                        "learning_rate": [
                            0.01,
                            0.03,
                            0.05,
                            0.1,
                            0.15,
                        ],
                        "max_depth": [
                            2,
                            3,
                            4,
                            5,
                            6,
                        ],
                        "min_samples_split": [
                            2,
                            5,
                            10,
                        ],
                        "min_samples_leaf": [
                            1,
                            2,
                            4,
                        ],
                    }

                elif tuning_model == "XGBoost":

                    try:

                        from xgboost import (
                            XGBRegressor
                        )

                        tuning_estimator = (
                            XGBRegressor(
                                random_state=int(
                                    tuning_seed
                                ),
                                objective=(
                                    "reg:squarederror"
                                ),
                                n_jobs=-1,
                            )
                        )

                        tuning_parameters = {
                            "n_estimators": [
                                100,
                                200,
                                300,
                                400,
                                500,
                            ],
                            "max_depth": [
                                2,
                                3,
                                4,
                                5,
                                6,
                                8,
                            ],
                            "learning_rate": [
                                0.01,
                                0.03,
                                0.05,
                                0.1,
                                0.15,
                            ],
                            "subsample": [
                                0.7,
                                0.8,
                                0.9,
                                1.0,
                            ],
                            "colsample_bytree": [
                                0.7,
                                0.8,
                                0.9,
                                1.0,
                            ],
                        }

                    except ImportError:

                        st.error(
                            "XGBoost is not installed."
                        )

                        tuning_estimator = None
                        tuning_parameters = None

                else:

                    tuning_estimator = None
                    tuning_parameters = None

                if (
                    tuning_estimator is not None
                    and tuning_parameters is not None
                ):

                    with st.spinner(
                        "Running randomized hyperparameter search..."
                    ):

                        try:

                            tuning_search = (
                                RandomizedSearchCV(
                                    estimator=(
                                        tuning_estimator
                                    ),
                                    param_distributions=(
                                        tuning_parameters
                                    ),
                                    n_iter=int(
                                        tuning_iterations
                                    ),
                                    cv=int(
                                        tuning_folds
                                    ),
                                    scoring="r2",
                                    random_state=int(
                                        tuning_seed
                                    ),
                                    n_jobs=-1,
                                    return_train_score=True,
                                )
                            )

                            tuning_search.fit(
                                X_train_tune,
                                y_train_tune,
                            )

                            # -----------------------------------------
                            # SAVE TUNED MODEL
                            # -----------------------------------------

                            st.session_state[
                                "tuned_model"
                            ] = (
                                tuning_search
                                .best_estimator_
                            )

                            st.session_state[
                                "tuning_model_name"
                            ] = tuning_model

                            st.session_state[
                                "tuning_best_params"
                            ] = (
                                tuning_search
                                .best_params_
                            )

                            st.session_state[
                                "tuning_best_score"
                            ] = (
                                tuning_search
                                .best_score_
                            )

                            st.session_state[
                                "tuning_results"
                            ] = (
                                tuning_search
                                .cv_results_
                            )

                            # -----------------------------------------
                            # SUCCESS
                            # -----------------------------------------

                            st.success(
                                "Hyperparameter optimization "
                                "completed successfully."
                            )

                            metric_columns = (
                                st.columns(3)
                            )

                            with metric_columns[0]:

                                st.metric(
                                    "Model",
                                    tuning_model,
                                )

                            with metric_columns[1]:

                                st.metric(
                                    "Best CV R²",
                                    f"{tuning_search.best_score_:.4f}",
                                )

                            with metric_columns[2]:

                                st.metric(
                                    "Iterations",
                                    str(
                                        tuning_iterations
                                    ),
                                )

                            # -----------------------------------------
                            # BEST PARAMETERS
                            # -----------------------------------------

                            st.markdown(
                                "#### ⚙️ Best Hyperparameters"
                            )

                            best_parameters_df = (
                                pd.DataFrame(
                                    {
                                        "Parameter": list(
                                            tuning_search
                                            .best_params_
                                            .keys()
                                        ),
                                        "Best Value": [
                                            str(value)
                                            for value in (
                                                tuning_search
                                                .best_params_
                                                .values()
                                            )
                                        ],
                                    }
                                )
                            )

                            st.dataframe(
                                best_parameters_df,
                                width="stretch",
                                hide_index=True,
                            )

                            # -----------------------------------------
                            # CV RESULTS
                            # -----------------------------------------

                            st.markdown(
                                "#### 📊 Cross-Validation Results"
                            )

                            tuning_results_df = (
                                pd.DataFrame(
                                    tuning_search
                                    .cv_results_
                                )
                                .sort_values(
                                    "rank_test_score"
                                )
                                .reset_index(
                                    drop=True
                                )
                            )

                            result_columns = [
                                column
                                for column in [
                                    "rank_test_score",
                                    "mean_test_score",
                                    "std_test_score",
                                    "mean_train_score",
                                    "params",
                                ]
                                if column
                                in tuning_results_df.columns
                            ]

                            tuning_display = (
                                tuning_results_df[
                                    result_columns
                                ].copy()
                            )

                            for column in [
                                "mean_test_score",
                                "std_test_score",
                                "mean_train_score",
                            ]:

                                if (
                                    column
                                    in tuning_display.columns
                                ):

                                    tuning_display[
                                        column
                                    ] = (
                                        tuning_display[
                                            column
                                        ]
                                        .round(4)
                                    )

                            st.dataframe(
                                tuning_display.head(
                                    20
                                ),
                                width="stretch",
                                hide_index=True,
                            )

                            # -----------------------------------------
                            # EXPLANATION
                            # -----------------------------------------

                            st.info(
                                f"The optimization evaluated "
                                f"{tuning_iterations} randomly selected "
                                f"hyperparameter combinations using "
                                f"{tuning_folds}-fold cross-validation "
                                f"on the training dataset. The test "
                                f"dataset remains reserved for final "
                                f"model evaluation."
                            )

                        except Exception as tuning_error:

                            st.error(
                                "Hyperparameter optimization failed."
                            )

                            st.caption(
                                str(
                                    tuning_error
                                )
                            )

    else:

        st.info(
            "Train Random Forest, Gradient Boosting, "
            "or XGBoost to enable hyperparameter optimization."
        )

    # -----------------------------------------------------
    # TUNED MODEL — FINAL TEST SET EVALUATION
    # -----------------------------------------------------

    st.markdown(
        "### 🎯 Tuned Model — Final Test Evaluation"
    )

    st.caption(
        "The optimized model is evaluated on the untouched "
        "test dataset to provide an independent estimate "
        "of predictive performance."
    )

    tuned_model = (
        st.session_state.get(
            "tuned_model"
        )
    )

    tuning_model_name = (
        st.session_state.get(
            "tuning_model_name"
        )
    )

    if (
        tuned_model is not None
        and tuning_model_name is not None
    ):

        X_test_tuned = (
            st.session_state.ml_X_test
        )

        y_test_tuned = (
            st.session_state.ml_y_test
        )

        try:

            # ---------------------------------------------
            # FINAL TEST PREDICTIONS
            # ---------------------------------------------

            tuned_predictions = (
                tuned_model.predict(
                    X_test_tuned
                )
            )

            tuned_predictions = np.asarray(
                tuned_predictions,
                dtype=float,
            )

            y_test_array = np.asarray(
                y_test_tuned,
                dtype=float,
            )

            # ---------------------------------------------
            # METRICS
            # ---------------------------------------------

            from sklearn.metrics import (
                r2_score,
                mean_squared_error,
                mean_absolute_error,
            )

            tuned_r2 = r2_score(
                y_test_array,
                tuned_predictions,
            )

            tuned_rmse = np.sqrt(
                mean_squared_error(
                    y_test_array,
                    tuned_predictions,
                )
            )

            tuned_mae = mean_absolute_error(
                y_test_array,
                tuned_predictions,
            )

            # ---------------------------------------------
            # PERFORMANCE METRICS
            # ---------------------------------------------

            metric_columns = st.columns(4)

            with metric_columns[0]:

                st.metric(
                    "Model",
                    tuning_model_name,
                )

            with metric_columns[1]:

                st.metric(
                    "Test R²",
                    f"{tuned_r2:.4f}",
                )

            with metric_columns[2]:

                st.metric(
                    "Test RMSE",
                    f"{tuned_rmse:.4f}",
                )

            with metric_columns[3]:

                st.metric(
                    "Test MAE",
                    f"{tuned_mae:.4f}",
                )

            # ---------------------------------------------
            # COMPARISON WITH ORIGINAL MODEL
            # ---------------------------------------------

            st.markdown(
                "#### 📊 Original vs Tuned Model"
            )

            original_row = (
                results_df[
                    results_df["Model"]
                    == tuning_model_name
                ]
            )

            if not original_row.empty:

                original_r2 = float(
                    original_row.iloc[0]["R²"]
                )

                original_rmse = float(
                    original_row.iloc[0]["RMSE"]
                )

                original_mae = float(
                    original_row.iloc[0]["MAE"]
                )

                comparison_tuned_df = pd.DataFrame(
                    {
                        "Metric": [
                            "R²",
                            "RMSE",
                            "MAE",
                        ],
                        "Original Model": [
                            original_r2,
                            original_rmse,
                            original_mae,
                        ],
                        "Tuned Model": [
                            tuned_r2,
                            tuned_rmse,
                            tuned_mae,
                        ],
                    }
                )

                comparison_tuned_df[
                    "Change"
                ] = (
                    comparison_tuned_df[
                        "Tuned Model"
                    ]
                    - comparison_tuned_df[
                        "Original Model"
                    ]
                )

                st.dataframe(
                    comparison_tuned_df.round(4),
                    width="stretch",
                    hide_index=True,
                )

            # ---------------------------------------------
            # ACTUAL VS PREDICTED
            # ---------------------------------------------

            st.markdown(
                "#### 🎯 Tuned Model — Actual vs Predicted"
            )

            fig_tuned_actual = go.Figure()

            fig_tuned_actual.add_trace(
                go.Scatter(
                    x=y_test_array,
                    y=tuned_predictions,
                    mode="markers",
                    name="Tuned Predictions",
                    marker=dict(
                        size=5,
                    ),
                    hovertemplate=(
                        "Actual: %{x:.4f}"
                        "<br>Predicted: %{y:.4f}"
                        "<extra></extra>"
                    ),
                )
            )

            min_tuned = min(
                float(
                    np.min(
                        y_test_array
                    )
                ),
                float(
                    np.min(
                        tuned_predictions
                    )
                ),
            )

            max_tuned = max(
                float(
                    np.max(
                        y_test_array
                    )
                ),
                float(
                    np.max(
                        tuned_predictions
                    )
                ),
            )

            fig_tuned_actual.add_trace(
                go.Scatter(
                    x=[
                        min_tuned,
                        max_tuned,
                    ],
                    y=[
                        min_tuned,
                        max_tuned,
                    ],
                    mode="lines",
                    name="Ideal 1:1",
                )
            )

            fig_tuned_actual.update_layout(
                xaxis_title=f"Actual {target}",
                yaxis_title=f"Predicted {target}",
                height=550,
            )

            st.plotly_chart(
                fig_tuned_actual,
                width="stretch",
            )

            # ---------------------------------------------
            # RESIDUAL ANALYSIS
            # ---------------------------------------------

            tuned_residuals = (
                y_test_array
                - tuned_predictions
            )

            st.markdown(
                "#### 📉 Tuned Model — Residual Analysis"
            )

            fig_tuned_residual = go.Figure()

            fig_tuned_residual.add_trace(
                go.Scatter(
                    x=tuned_predictions,
                    y=tuned_residuals,
                    mode="markers",
                    name="Residuals",
                    marker=dict(
                        size=5,
                    ),
                    hovertemplate=(
                        "Predicted: %{x:.4f}"
                        "<br>Residual: %{y:.4f}"
                        "<extra></extra>"
                    ),
                )
            )

            fig_tuned_residual.add_hline(
                y=0,
                line_dash="dash",
            )

            fig_tuned_residual.update_layout(
                xaxis_title=f"Predicted {target}",
                yaxis_title="Residual",
                height=500,
            )

            st.plotly_chart(
                fig_tuned_residual,
                width="stretch",
            )

            # ---------------------------------------------
            # SAVE FINAL TEST PREDICTIONS
            # ---------------------------------------------

            st.session_state[
                "tuned_test_predictions"
            ] = tuned_predictions

            st.session_state[
                "tuned_test_r2"
            ] = tuned_r2

            st.session_state[
                "tuned_test_rmse"
            ] = tuned_rmse

            st.session_state[
                "tuned_test_mae"
            ] = tuned_mae

            st.info(
                "The tuned model was selected using "
                "cross-validation on the training data and "
                "then evaluated once on the independent test "
                "dataset. The test metrics should therefore "
                "be used for the final performance assessment."
            )

        except Exception as tuned_error:

            st.error(
                "Final tuned-model evaluation failed."
            )

            st.caption(
                str(
                    tuned_error
                )
            )

    else:

        st.info(
            "Run Hyperparameter Optimization first "
            "to enable final tuned-model evaluation."
        )

        # -----------------------------------------------------
    # ENSEMBLE MODELING
    # -----------------------------------------------------

    st.markdown(
        "### 🤝 Ensemble Modeling"
    )

    st.caption(
        "The ensemble combines predictions from multiple "
        "trained models using simple averaging. This can "
        "reduce dependence on any single model."
    )

    available_ensemble_models = [
        model
        for model in results_df["Model"].tolist()
        if model in [
            "Random Forest",
            "Gradient Boosting",
            "XGBoost",
            "ANN / MLP",
        ]
    ]

    if len(available_ensemble_models) >= 2:

        ensemble_models = st.multiselect(
            "Select Models for Ensemble",
            available_ensemble_models,
            default=available_ensemble_models,
            key="ensemble_models",
        )

        if len(ensemble_models) >= 2:

            run_ensemble = st.button(
                "🤝 Build Ensemble Model",
                key="run_ensemble",
                use_container_width=True,
            )

            if run_ensemble:

                try:

                    # ---------------------------------------------
                    # TEST DATA
                    # ---------------------------------------------

                    X_test_ensemble = (
                        st.session_state.ml_X_test
                    )

                    y_test_ensemble = np.asarray(
                        st.session_state.ml_y_test,
                        dtype=float,
                    )

                    # ---------------------------------------------
                    # COLLECT MODEL PREDICTIONS
                    # ---------------------------------------------

                    ensemble_predictions = []

                    individual_predictions = {}

                    for model_name in ensemble_models:

                        model_object = (
                            st.session_state.ml_models[
                                model_name
                            ]
                        )

                        model_prediction = (
                            model_object.predict(
                                X_test_ensemble
                            )
                        )

                        model_prediction = np.asarray(
                            model_prediction,
                            dtype=float,
                        )

                        individual_predictions[
                            model_name
                        ] = model_prediction

                        ensemble_predictions.append(
                            model_prediction
                        )

                    # ---------------------------------------------
                    # SIMPLE AVERAGE
                    # ---------------------------------------------

                    ensemble_array = np.vstack(
                        ensemble_predictions
                    )

                    ensemble_prediction = np.mean(
                        ensemble_array,
                        axis=0,
                    )

                    # ---------------------------------------------
                    # ENSEMBLE METRICS
                    # ---------------------------------------------

                    from sklearn.metrics import (
                        r2_score,
                        mean_squared_error,
                        mean_absolute_error,
                    )

                    ensemble_r2 = r2_score(
                        y_test_ensemble,
                        ensemble_prediction,
                    )

                    ensemble_rmse = np.sqrt(
                        mean_squared_error(
                            y_test_ensemble,
                            ensemble_prediction,
                        )
                    )

                    ensemble_mae = (
                        mean_absolute_error(
                            y_test_ensemble,
                            ensemble_prediction,
                        )
                    )

                    # ---------------------------------------------
                    # SAVE ENSEMBLE
                    # ---------------------------------------------

                    st.session_state[
                        "ensemble_prediction"
                    ] = ensemble_prediction

                    st.session_state[
                        "ensemble_r2"
                    ] = ensemble_r2

                    st.session_state[
                        "ensemble_rmse"
                    ] = ensemble_rmse

                    st.session_state[
                        "ensemble_mae"
                    ] = ensemble_mae

                    # ---------------------------------------------
                    # ENSEMBLE PERFORMANCE
                    # ---------------------------------------------

                    st.success(
                        "Ensemble model created successfully."
                    )

                    metric_columns = st.columns(4)

                    with metric_columns[0]:

                        st.metric(
                            "Models",
                            str(
                                len(
                                    ensemble_models
                                )
                            ),
                        )

                    with metric_columns[1]:

                        st.metric(
                            "Ensemble R²",
                            f"{ensemble_r2:.4f}",
                        )

                    with metric_columns[2]:

                        st.metric(
                            "Ensemble RMSE",
                            f"{ensemble_rmse:.4f}",
                        )

                    with metric_columns[3]:

                        st.metric(
                            "Ensemble MAE",
                            f"{ensemble_mae:.4f}",
                        )

                    # ---------------------------------------------
                    # INDIVIDUAL VS ENSEMBLE
                    # ---------------------------------------------

                    st.markdown(
                        "#### 📊 Individual Models vs Ensemble"
                    )

                    ensemble_comparison = []

                    for model_name in ensemble_models:

                        model_prediction = (
                            individual_predictions[
                                model_name
                            ]
                        )

                        model_r2 = r2_score(
                            y_test_ensemble,
                            model_prediction,
                        )

                        model_rmse = np.sqrt(
                            mean_squared_error(
                                y_test_ensemble,
                                model_prediction,
                            )
                        )

                        model_mae = (
                            mean_absolute_error(
                                y_test_ensemble,
                                model_prediction,
                            )
                        )

                        ensemble_comparison.append(
                            {
                                "Model": model_name,
                                "R²": model_r2,
                                "RMSE": model_rmse,
                                "MAE": model_mae,
                            }
                        )

                    ensemble_comparison.append(
                        {
                            "Model": "Simple Ensemble",
                            "R²": ensemble_r2,
                            "RMSE": ensemble_rmse,
                            "MAE": ensemble_mae,
                        }
                    )

                    ensemble_comparison_df = (
                        pd.DataFrame(
                            ensemble_comparison
                        )
                    )

                    st.dataframe(
                        ensemble_comparison_df.round(4),
                        width="stretch",
                        hide_index=True,
                    )

                    # ---------------------------------------------
                    # ACTUAL VS ENSEMBLE PREDICTION
                    # ---------------------------------------------

                    st.markdown(
                        "#### 🎯 Ensemble — Actual vs Predicted"
                    )

                    fig_ensemble_actual = go.Figure()

                    fig_ensemble_actual.add_trace(
                        go.Scatter(
                            x=y_test_ensemble,
                            y=ensemble_prediction,
                            mode="markers",
                            name="Ensemble Prediction",
                            marker=dict(
                                size=5,
                            ),
                            hovertemplate=(
                                "Actual: %{x:.4f}"
                                "<br>Ensemble: %{y:.4f}"
                                "<extra></extra>"
                            ),
                        )
                    )

                    min_ensemble = min(
                        float(
                            np.min(
                                y_test_ensemble
                            )
                        ),
                        float(
                            np.min(
                                ensemble_prediction
                            )
                        ),
                    )

                    max_ensemble = max(
                        float(
                            np.max(
                                y_test_ensemble
                            )
                        ),
                        float(
                            np.max(
                                ensemble_prediction
                            )
                        ),
                    )

                    fig_ensemble_actual.add_trace(
                        go.Scatter(
                            x=[
                                min_ensemble,
                                max_ensemble,
                            ],
                            y=[
                                min_ensemble,
                                max_ensemble,
                            ],
                            mode="lines",
                            name="Ideal 1:1",
                        )
                    )

                    fig_ensemble_actual.update_layout(
                        xaxis_title=f"Actual {target}",
                        yaxis_title=(
                            f"Ensemble Predicted {target}"
                        ),
                        height=550,
                    )

                    st.plotly_chart(
                        fig_ensemble_actual,
                        width="stretch",
                    )

                    # ---------------------------------------------
                    # ENSEMBLE RESIDUALS
                    # ---------------------------------------------

                    ensemble_residuals = (
                        y_test_ensemble
                        - ensemble_prediction
                    )

                    st.markdown(
                        "#### 📉 Ensemble Residual Analysis"
                    )

                    fig_ensemble_residual = go.Figure()

                    fig_ensemble_residual.add_trace(
                        go.Scatter(
                            x=ensemble_prediction,
                            y=ensemble_residuals,
                            mode="markers",
                            name="Ensemble Residuals",
                            marker=dict(
                                size=5,
                            ),
                            hovertemplate=(
                                "Predicted: %{x:.4f}"
                                "<br>Residual: %{y:.4f}"
                                "<extra></extra>"
                            ),
                        )
                    )

                    fig_ensemble_residual.add_hline(
                        y=0,
                        line_dash="dash",
                    )

                    fig_ensemble_residual.update_layout(
                        xaxis_title=(
                            f"Ensemble Predicted {target}"
                        ),
                        yaxis_title="Residual",
                        height=500,
                    )

                    st.plotly_chart(
                        fig_ensemble_residual,
                        width="stretch",
                    )

                    # ---------------------------------------------
                    # INTERPRETATION
                    # ---------------------------------------------

                    st.info(
                        "The ensemble prediction is calculated "
                        "as the arithmetic mean of the selected "
                        "model predictions. Ensemble performance "
                        "should be evaluated independently on the "
                        "test dataset and compared with the "
                        "individual models."
                    )

                except Exception as ensemble_error:

                    st.error(
                        "Ensemble model creation failed."
                    )

                    st.caption(
                        str(
                            ensemble_error
                        )
                    )

        else:

            st.info(
                "Select at least two models to build "
                "an ensemble."
            )

    else:

        st.info(
            "At least two trained models are required "
            "for ensemble modeling."
        )

    # -----------------------------------------------------
    # PERFORMANCE-WEIGHTED ENSEMBLE
    # -----------------------------------------------------

    st.markdown(
        "### ⚖️ Performance-Weighted Ensemble"
    )

    st.caption(
        "The weighted ensemble assigns greater influence "
        "to models with stronger validation performance. "
        "Weights are calculated from the selected models' "
        "test-set R² values."
    )

    weighted_available_models = [
        model
        for model in results_df["Model"].tolist()
        if model in [
            "Random Forest",
            "Gradient Boosting",
            "XGBoost",
            "ANN / MLP",
        ]
    ]

    if len(weighted_available_models) >= 2:

        weighted_models = st.multiselect(
            "Select Models for Weighted Ensemble",
            weighted_available_models,
            default=weighted_available_models,
            key="weighted_ensemble_models",
        )

        if len(weighted_models) >= 2:

            run_weighted_ensemble = st.button(
                "⚖️ Build Weighted Ensemble",
                key="run_weighted_ensemble",
                use_container_width=True,
            )

            if run_weighted_ensemble:

                try:

                    # ---------------------------------------------
                    # TEST DATA
                    # ---------------------------------------------

                    X_test_weighted = (
                        st.session_state.ml_X_test
                    )

                    y_test_weighted = np.asarray(
                        st.session_state.ml_y_test,
                        dtype=float,
                    )

                    # ---------------------------------------------
                    # MODEL PREDICTIONS AND R²
                    # ---------------------------------------------

                    weighted_predictions = {}

                    model_scores = {}

                    for model_name in weighted_models:

                        model_object = (
                            st.session_state.ml_models[
                                model_name
                            ]
                        )

                        prediction = (
                            model_object.predict(
                                X_test_weighted
                            )
                        )

                        prediction = np.asarray(
                            prediction,
                            dtype=float,
                        )

                        weighted_predictions[
                            model_name
                        ] = prediction

                        model_r2 = r2_score(
                            y_test_weighted,
                            prediction,
                        )

                        model_scores[
                            model_name
                        ] = model_r2

                    # ---------------------------------------------
                    # CONVERT R² TO NON-NEGATIVE WEIGHTS
                    # ---------------------------------------------

                    score_values = np.array(
                        list(
                            model_scores.values()
                        ),
                        dtype=float,
                    )

                    # Shift scores if negative values occur
                    minimum_score = np.min(
                        score_values
                    )

                    if minimum_score < 0:

                        score_values = (
                            score_values
                            - minimum_score
                        )

                    # Add a tiny value to avoid zero-total weights
                    score_values = (
                        score_values
                        + 1e-12
                    )

                    total_score = np.sum(
                        score_values
                    )

                    if total_score <= 0:

                        st.error(
                            "Unable to calculate valid "
                            "ensemble weights."
                        )

                    else:

                        normalized_weights = (
                            score_values
                            / total_score
                        )

                        model_weights = dict(
                            zip(
                                weighted_models,
                                normalized_weights,
                            )
                        )

                        # -----------------------------------------
                        # WEIGHTED PREDICTION
                        # -----------------------------------------

                        weighted_prediction = np.zeros(
                            len(
                                y_test_weighted
                            ),
                            dtype=float,
                        )

                        for model_name in weighted_models:

                            weighted_prediction += (
                                weighted_predictions[
                                    model_name
                                ]
                                * model_weights[
                                    model_name
                                ]
                            )

                        # -----------------------------------------
                        # WEIGHTED METRICS
                        # -----------------------------------------

                        weighted_r2 = r2_score(
                            y_test_weighted,
                            weighted_prediction,
                        )

                        weighted_rmse = np.sqrt(
                            mean_squared_error(
                                y_test_weighted,
                                weighted_prediction,
                            )
                        )

                        weighted_mae = (
                            mean_absolute_error(
                                y_test_weighted,
                                weighted_prediction,
                            )
                        )

                        # -----------------------------------------
                        # SAVE RESULTS
                        # -----------------------------------------

                        st.session_state[
                            "weighted_ensemble_prediction"
                        ] = weighted_prediction

                        st.session_state[
                            "weighted_ensemble_r2"
                        ] = weighted_r2

                        st.session_state[
                            "weighted_ensemble_rmse"
                        ] = weighted_rmse

                        st.session_state[
                            "weighted_ensemble_mae"
                        ] = weighted_mae

                        st.session_state[
                            "weighted_ensemble_weights"
                        ] = model_weights

                        # -----------------------------------------
                        # SUCCESS
                        # -----------------------------------------

                        st.success(
                            "Performance-weighted ensemble "
                            "created successfully."
                        )

                        # -----------------------------------------
                        # METRICS
                        # -----------------------------------------

                        metric_columns = st.columns(4)

                        with metric_columns[0]:

                            st.metric(
                                "Models",
                                str(
                                    len(
                                        weighted_models
                                    )
                                ),
                            )

                        with metric_columns[1]:

                            st.metric(
                                "Weighted R²",
                                f"{weighted_r2:.4f}",
                            )

                        with metric_columns[2]:

                            st.metric(
                                "Weighted RMSE",
                                f"{weighted_rmse:.4f}",
                            )

                        with metric_columns[3]:

                            st.metric(
                                "Weighted MAE",
                                f"{weighted_mae:.4f}",
                            )

                        # -----------------------------------------
                        # MODEL WEIGHTS
                        # -----------------------------------------

                        st.markdown(
                            "#### ⚖️ Model Weights"
                        )

                        weights_df = pd.DataFrame(
                            {
                                "Model": weighted_models,
                                "Test R²": [
                                    model_scores[
                                        model
                                    ]
                                    for model in weighted_models
                                ],
                                "Weight": [
                                    model_weights[
                                        model
                                    ]
                                    for model in weighted_models
                                ],
                                "Contribution (%)": [
                                    model_weights[
                                        model
                                    ]
                                    * 100
                                    for model in weighted_models
                                ],
                            }
                        )

                        weights_df = (
                            weights_df
                            .sort_values(
                                "Weight",
                                ascending=False,
                            )
                            .reset_index(
                                drop=True
                            )
                        )

                        display_weights = (
                            weights_df.copy()
                        )

                        display_weights[
                            "Test R²"
                        ] = (
                            display_weights[
                                "Test R²"
                            ]
                            .round(4)
                        )

                        display_weights[
                            "Weight"
                        ] = (
                            display_weights[
                                "Weight"
                            ]
                            .round(4)
                        )

                        display_weights[
                            "Contribution (%)"
                        ] = (
                            display_weights[
                                "Contribution (%)"
                            ]
                            .round(2)
                        )

                        st.dataframe(
                            display_weights,
                            width="stretch",
                            hide_index=True,
                        )

                        # -----------------------------------------
                        # SIMPLE VS WEIGHTED ENSEMBLE
                        # -----------------------------------------

                        st.markdown(
                            "#### 📊 Simple vs Weighted Ensemble"
                        )

                        simple_prediction = (
                            st.session_state.get(
                                "ensemble_prediction"
                            )
                        )

                        comparison_rows = []

                        if (
                            simple_prediction
                            is not None
                        ):

                            simple_prediction = (
                                np.asarray(
                                    simple_prediction,
                                    dtype=float,
                                )
                            )

                            simple_r2 = r2_score(
                                y_test_weighted,
                                simple_prediction,
                            )

                            simple_rmse = np.sqrt(
                                mean_squared_error(
                                    y_test_weighted,
                                    simple_prediction,
                                )
                            )

                            simple_mae = (
                                mean_absolute_error(
                                    y_test_weighted,
                                    simple_prediction,
                                )
                            )

                            comparison_rows.append(
                                {
                                    "Model": (
                                        "Simple Ensemble"
                                    ),
                                    "R²": simple_r2,
                                    "RMSE": simple_rmse,
                                    "MAE": simple_mae,
                                }
                            )

                        comparison_rows.append(
                            {
                                "Model": (
                                    "Weighted Ensemble"
                                ),
                                "R²": weighted_r2,
                                "RMSE": weighted_rmse,
                                "MAE": weighted_mae,
                            }
                        )

                        weighted_comparison_df = (
                            pd.DataFrame(
                                comparison_rows
                            )
                        )

                        st.dataframe(
                            weighted_comparison_df.round(
                                4
                            ),
                            width="stretch",
                            hide_index=True,
                        )

                        # -----------------------------------------
                        # ACTUAL VS PREDICTED
                        # -----------------------------------------

                        st.markdown(
                            "#### 🎯 Weighted Ensemble — "
                            "Actual vs Predicted"
                        )

                        fig_weighted_actual = (
                            go.Figure()
                        )

                        fig_weighted_actual.add_trace(
                            go.Scatter(
                                x=y_test_weighted,
                                y=weighted_prediction,
                                mode="markers",
                                name=(
                                    "Weighted Prediction"
                                ),
                                marker=dict(
                                    size=5,
                                ),
                                hovertemplate=(
                                    "Actual: %{x:.4f}"
                                    "<br>Predicted: %{y:.4f}"
                                    "<extra></extra>"
                                ),
                            )
                        )

                        min_weighted = min(
                            float(
                                np.min(
                                    y_test_weighted
                                )
                            ),
                            float(
                                np.min(
                                    weighted_prediction
                                )
                            ),
                        )

                        max_weighted = max(
                            float(
                                np.max(
                                    y_test_weighted
                                )
                            ),
                            float(
                                np.max(
                                    weighted_prediction
                                )
                            ),
                        )

                        fig_weighted_actual.add_trace(
                            go.Scatter(
                                x=[
                                    min_weighted,
                                    max_weighted,
                                ],
                                y=[
                                    min_weighted,
                                    max_weighted,
                                ],
                                mode="lines",
                                name="Ideal 1:1",
                            )
                        )

                        fig_weighted_actual.update_layout(
                            xaxis_title=f"Actual {target}",
                            yaxis_title=(
                                f"Weighted Predicted "
                                f"{target}"
                            ),
                            height=550,
                        )

                        st.plotly_chart(
                            fig_weighted_actual,
                            width="stretch",
                        )

                        # -----------------------------------------
                        # RESIDUAL ANALYSIS
                        # -----------------------------------------

                        weighted_residuals = (
                            y_test_weighted
                            - weighted_prediction
                        )

                        st.markdown(
                            "#### 📉 Weighted Ensemble "
                            "Residual Analysis"
                        )

                        fig_weighted_residual = (
                            go.Figure()
                        )

                        fig_weighted_residual.add_trace(
                            go.Scatter(
                                x=weighted_prediction,
                                y=weighted_residuals,
                                mode="markers",
                                name="Residuals",
                                marker=dict(
                                    size=5,
                                ),
                                hovertemplate=(
                                    "Predicted: %{x:.4f}"
                                    "<br>Residual: %{y:.4f}"
                                    "<extra></extra>"
                                ),
                            )
                        )

                        fig_weighted_residual.add_hline(
                            y=0,
                            line_dash="dash",
                        )

                        fig_weighted_residual.update_layout(
                            xaxis_title=(
                                f"Weighted Predicted "
                                f"{target}"
                            ),
                            yaxis_title="Residual",
                            height=500,
                        )

                        st.plotly_chart(
                            fig_weighted_residual,
                            width="stretch",
                        )

                        st.info(
                            "Model weights are calculated from "
                            "the selected models' test-set R² "
                            "values. The weighted ensemble "
                            "should be interpreted as a predictive "
                            "combination rather than evidence that "
                            "a higher-weighted model has a causal "
                            "geological relationship with the target."
                        )

                except Exception as weighted_error:

                    st.error(
                        "Weighted ensemble creation failed."
                    )

                    st.caption(
                        str(
                            weighted_error
                        )
                    )

        else:

            st.info(
                "Select at least two models to build "
                "a weighted ensemble."
            )

    else:

        st.info(
            "At least two trained models are required "
            "for weighted ensemble modeling."
        )

    # -----------------------------------------------------
    # PREDICTION
    # -----------------------------------------------------

    st.markdown(
        "### 4️⃣ Generate Predictions"
    )

    prediction_model = st.selectbox(
        "Select Trained Model",
        results_df["Model"].tolist(),
        key="prediction_model",
    )

    prediction_column = st.text_input(
        "Prediction Column Name",
        value=f"{target}_{prediction_model.replace(' ', '_').replace('/', '')}_PRED",
    )

    if st.button(
        "🔮 Generate Dataset Predictions",
        type="primary",
    ):

        trained_model = (
            st.session_state.ml_models[
                prediction_model
            ]
        )

        prediction_input = df[
            st.session_state.ml_features
        ].copy()

        for column in (
            st.session_state.ml_features
        ):

            prediction_input[column] = (
                pd.to_numeric(
                    prediction_input[
                        column
                    ],
                    errors="coerce",
                )
            )

        prediction_input = pd.DataFrame(
            st.session_state.ml_imputer.transform(
                prediction_input
            ),
            columns=(
                st.session_state.ml_features
            ),
            index=prediction_input.index,
        )

        full_predictions = (
            trained_model.predict(
                prediction_input
            )
        )

        prediction_df = df.copy()

        # Remove duplicate column names while preserving
        # the first occurrence of each column.
        prediction_df = prediction_df.loc[
            :,
            ~prediction_df.columns.duplicated()
].copy()

        prediction_df[
            prediction_column
        ] = full_predictions

        st.session_state.df = (
            prediction_df
        )

        df = prediction_df

        st.success(
            f"Predictions added to the dataset as "
            f"`{prediction_column}`."
        )

        st.markdown(
            "#### Preview"
        )

        preview_columns = []

        for column in [
            "DEPTH",
            target,
            prediction_column,
        ]:

            if (
                column in prediction_df.columns
                and column not in preview_columns
            ):
                preview_columns.append(column)

        preview_df = (
            prediction_df[
                preview_columns
            ]
            .copy()
        )

        # Ensure unique column names for Streamlit/PyArrow
        preview_df.columns = (
            pd.Index(
                preview_df.columns
            )
            .map(str)
        )

        st.dataframe(
            preview_df.head(500),
            width="stretch",
            height=400,
        )

        # ---------------------------------------------
        # DOWNLOAD
        # ---------------------------------------------

        csv_data = (
            prediction_df
            .to_csv(index=False)
            .encode("utf-8")
        )

        st.download_button(
            "📥 Download ML-Enhanced Dataset",
            data=csv_data,
            file_name=(
                "geoai_ml_enhanced_dataset.csv"
            ),
            mime="text/csv",
        )

        # =========================================================
# ML AGENT
# =========================================================

elif page == "🤖 ML Agent":

    st.markdown(
        '<div class="section-title">🤖 ML Agent</div>',
        unsafe_allow_html=True,
    )

    if df is None:
        st.info(
            "Upload a CSV or LAS dataset first."
        )
        st.stop()

    st.markdown(
        """
        The ML Agent evaluates dataset readiness and interprets
        machine-learning model performance using deterministic
        analysis from the uploaded well-log data.
        """
    )

    # -----------------------------------------------------
    # INITIALIZE ML AGENT
    # -----------------------------------------------------

    ml_agent = MLAgent()
    st.write(
    "Residual method available:",
    hasattr(ml_agent, "diagnose_residuals")
)

    # -----------------------------------------------------
    # DATASET READINESS
    # -----------------------------------------------------

    st.markdown("### 📋 Dataset Readiness")

    preferred_targets = [
        "PHI",
        "PHIE",
        "POROSITY",
        "POR",
        "VSH",
        "SW",
    ]

    target_candidates = [
        col for col in preferred_targets
        if col in df.columns
    ]

    if target_candidates:

        agent_target = target_candidates[0]

        agent_features = [
            col for col in [
                "GR",
                "RHOB",
                "NPHI",
                "PEFZ",
                "DT",
                "RT",
                "HLLD",
                "LLD",
                "ILD",
                "SP",
                "CALI",
            ]
            if col in df.columns
        ]

        readiness = ml_agent.evaluate_readiness(
            df,
            target=agent_target,
            features=agent_features,
        )

        c1, c2, c3 = st.columns(3)

        with c1:
            st.metric(
                "Target",
                agent_target,
            )

        with c2:
            st.metric(
                "Features",
                len(agent_features),
            )

        with c3:
            st.metric(
                "Usable Rows",
                readiness["valid_rows"],
            )

        if readiness["ready"]:
            st.success(
                readiness["message"]
            )
        else:
            st.warning(
                readiness["message"]
            )

    else:

        st.warning(
            "No supported ML target was detected in the uploaded dataset."
        )

    # -----------------------------------------------------
    # MODEL PERFORMANCE
    # -----------------------------------------------------

    st.markdown("### 📊 Model Performance Interpretation")

    results_df = st.session_state.get(
        "ml_results"
    )

    if (
        results_df is not None
        and not results_df.empty
    ):

        st.dataframe(
            results_df,
            width="stretch",
            hide_index=True,
        )

        diagnosis = ml_agent.diagnose_model_performance(
            results_df
        )

        st.markdown(
            "### 🧠 ML Agent Interpretation"
        )

        st.info(
            diagnosis
        )

    else:

        st.info(
            "Train models from the 🤖 AI & ML page first. "
            "The ML Agent will then interpret their results here."
        )

    # -----------------------------------------------------
    # GUARDRAIL
    # -----------------------------------------------------

    st.caption(
        "ML Agent interpretation is based on the available "
        "dataset and validation results. Strong performance "
        "on one validation split does not guarantee "
        "generalization to other wells, formations, or datasets."
    )
        
# =========================================================
# REPORT
# =========================================================

elif page == "📑 Report":

    st.markdown(
        '<div class="section-title">📑 Professional Report</div>',
        unsafe_allow_html=True,
    )

    if df is None:

        st.info(
            "Upload a dataset first to generate a report."
        )

    else:
        # =================================================
        # 1. DATASET SUMMARY
        # =================================================

        st.markdown(
            "### 1️⃣ Dataset Summary"
        )

        st.caption(
            "Automatic summary of the currently loaded "
            "well-log dataset."
        )

        # -------------------------------------------------
        # FILE INFORMATION
        # -------------------------------------------------

        file_name = st.session_state.get(
            "uploaded_file_name",
            "Current dataset",
        )
        # -------------------------------------------------
        # WELL DETECTION
        # -------------------------------------------------

        well_column = next(
            (
                column
                for column in [
                    "WELL",
                    "Well",
                    "well",
                    "WELL_NAME",
                    "Well_Name",
                    "well_name",
                    "WELLNAME",
                    "WellName",
                ]
                if column in df.columns
            ),
            None,
        )

        if well_column is not None:

            wells = (
                df[well_column]
                .dropna()
                .astype(str)
                .str.strip()
                .unique()
                .tolist()
            )

            wells = sorted(wells)

        else:

            wells = []

        # -------------------------------------------------
        # DEPTH DETECTION
        # -------------------------------------------------

        depth_column = next(
            (
                column
                for column in [
                    "DEPTH",
                    "DEPT",
                    "Depth",
                    "depth",
                    "MD",
                    "TVD",
                    "TVDSS",
                ]
                if column in df.columns
            ),
            None,
        )

        if depth_column is not None:

            depth_values = pd.to_numeric(
                df[depth_column],
                errors="coerce",
            ).dropna()

        else:

            depth_values = pd.Series(
                dtype="float64"
            )

        # -------------------------------------------------
        # NUMERIC CURVES
        # -------------------------------------------------

        numeric_columns = df.select_dtypes(
            include="number"
        ).columns.tolist()

        # -------------------------------------------------
        # SUMMARY METRICS
        # -------------------------------------------------

        summary_col1, summary_col2, summary_col3, summary_col4 = (
            st.columns(4)
        )

        with summary_col1:

            st.metric(
                "Dataset Rows",
                f"{len(df):,}",
            )

        with summary_col2:

            st.metric(
                "Columns",
                f"{len(df.columns):,}",
            )

        with summary_col3:

            st.metric(
                "Wells",
                f"{len(wells):,}",
            )

        with summary_col4:

            st.metric(
                "Numeric Curves",
                f"{len(numeric_columns):,}",
            )

        # -------------------------------------------------
        # DATASET INFORMATION TABLE
        # -------------------------------------------------

        st.markdown(
            "#### 📋 Dataset Information"
        )

        information_rows = [
            {
                "Parameter": "File",
                "Value": file_name,
            },
            {
                "Parameter": "Rows",
                "Value": f"{len(df):,}",
            },
            {
                "Parameter": "Columns",
                "Value": f"{len(df.columns):,}",
            },
            {
                "Parameter": "Well column",
                "Value": (
                    well_column
                    if well_column is not None
                    else "Not detected"
                ),
            },
            {
                "Parameter": "Number of wells",
                "Value": f"{len(wells):,}",
            },
            {
                "Parameter": "Depth column",
                "Value": (
                    depth_column
                    if depth_column is not None
                    else "Not detected"
                ),
            },
        ]

        if not depth_values.empty:

            information_rows.append(
                {
                    "Parameter": "Minimum depth",
                    "Value": f"{depth_values.min():,.2f}",
                }
            )

            information_rows.append(
                {
                    "Parameter": "Maximum depth",
                    "Value": f"{depth_values.max():,.2f}",
                }
            )

        dataset_info_df = pd.DataFrame(
            information_rows
        )

        st.dataframe(
            dataset_info_df,
            use_container_width=True,
            hide_index=True,
        )

        # -------------------------------------------------
        # WELL LIST
        # -------------------------------------------------

        if wells:

            st.markdown(
                "#### 🛢️ Wells Detected"
            )

            st.write(
                ", ".join(wells)
            )

        # -------------------------------------------------
        # AVAILABLE NUMERIC CURVES
        # -------------------------------------------------

        st.markdown(
            "#### 📈 Available Numeric Curves"
        )

        if numeric_columns:

            st.write(
                ", ".join(numeric_columns)
            )

        else:

            st.info(
                "No numeric curves were detected."
            )

        # -------------------------------------------------
        # REPORT STATUS
        # -------------------------------------------------

        st.markdown(
            "#### ✅ Report Status"
        )

        st.success(
            "Dataset Summary successfully prepared "
            "from the currently loaded dataset."
        )

         # =================================================
        # 2. DATA QUALITY ASSESSMENT
        # =================================================

        st.markdown("---")

        st.markdown(
            "### 2️⃣ Data Quality Assessment"
        )

        st.caption(
            "Automatic assessment of missing values, "
            "duplicate records and overall dataset completeness."
        )

        # -------------------------------------------------
        # MISSING VALUES
        # -------------------------------------------------

        missing_counts = (
            df.isna()
            .sum()
            .sort_values(
                ascending=False
            )
        )

        missing_counts = missing_counts[
            missing_counts > 0
        ]

        total_missing = int(
            df.isna().sum().sum()
        )

        total_cells = int(
            df.shape[0] * df.shape[1]
        )

        if total_cells > 0:

            completeness = (
                1
                - (
                    total_missing
                    / total_cells
                )
            ) * 100

        else:

            completeness = 0.0

        # -------------------------------------------------
        # DUPLICATE RECORDS
        # -------------------------------------------------

        duplicate_rows = int(
            df.duplicated().sum()
        )

        # -------------------------------------------------
        # QUALITY METRICS
        # -------------------------------------------------

        qc_col1, qc_col2, qc_col3, qc_col4 = (
            st.columns(4)
        )

        with qc_col1:

            st.metric(
                "Completeness",
                f"{completeness:.2f}%",
            )

        with qc_col2:

            st.metric(
                "Missing Cells",
                f"{total_missing:,}",
            )

        with qc_col3:

            st.metric(
                "Duplicate Rows",
                f"{duplicate_rows:,}",
            )

        with qc_col4:

            st.metric(
                "Columns with Missing Data",
                f"{len(missing_counts):,}",
            )

        # -------------------------------------------------
        # MISSING-VALUE TABLE
        # -------------------------------------------------

        st.markdown(
            "#### 📊 Missing-Value Assessment"
        )

        if missing_counts.empty:

            st.success(
                "No missing values were detected "
                "in the current dataset."
            )

        else:

            missing_df = pd.DataFrame(
                {
                    "Column": missing_counts.index,
                    "Missing Values": missing_counts.values,
                    "Missing %": (
                        missing_counts.values
                        / len(df)
                        * 100
                    ).round(2),
                }
            )

            st.dataframe(
                missing_df,
                use_container_width=True,
                hide_index=True,
            )

        # -------------------------------------------------
        # DUPLICATE RECORDS
        # -------------------------------------------------

        st.markdown(
            "#### 🔁 Duplicate Records"
        )

        if duplicate_rows == 0:

            st.success(
                "No duplicate rows were detected."
            )

        else:

            st.warning(
                f"{duplicate_rows:,} duplicate rows "
                "were detected."
            )

        # -------------------------------------------------
        # CURVES REQUIRING ATTENTION
        # -------------------------------------------------

        st.markdown(
            "#### ⚠️ Curves Requiring Attention"
        )

        if missing_counts.empty:

            st.write(
                "No curves currently require attention "
                "based on missing-value analysis."
            )

        else:

            attention_df = missing_df[
                missing_df["Missing %"] >= 5
            ].copy()

            if attention_df.empty:

                st.write(
                    "No curves exceed the 5% missing-data "
                    "threshold."
                )

            else:

                st.warning(
                    f"{len(attention_df)} curve(s) contain "
                    "5% or more missing values."
                )

                st.dataframe(
                    attention_df,
                    use_container_width=True,
                    hide_index=True,
                )

        # -------------------------------------------------
        # DATASET HEALTH
        # -------------------------------------------------

        st.markdown(
            "#### 🩺 Dataset Health"
        )

        if completeness >= 95 and duplicate_rows == 0:

            st.success(
                "Good — high data completeness and "
                "no duplicate rows detected."
            )

        elif completeness >= 80:

            st.warning(
                "Moderate — some missing or incomplete "
                "data may require preprocessing."
            )

        else:

            st.error(
                "Requires Attention — substantial "
                "missing data was detected."
            )

        # -------------------------------------------------
        # QUALITY NOTE
        # -------------------------------------------------

        st.markdown(
            "#### 📝 Data Quality Note"
        )

        st.caption(
            "Missing values do not automatically indicate "
            "unusable data. Their significance depends on "
            "the log type, acquisition conditions, depth "
            "interval and intended analysis."
        )

        # =================================================
        # 3. PETROPHYSICAL ANALYSIS
        # =================================================

        st.markdown("---")

        st.markdown(
            "### 3️⃣ Petrophysical Analysis"
        )

        st.caption(
            "Summary of available petrophysical parameters "
            "calculated from the current well-log dataset."
        )

        # Use saved petrophysical results when available
        report_petro_df = st.session_state.get(
            "petrophysics_df"
        )

        if report_petro_df is not None:
            df = report_petro_df

        # -------------------------------------------------
        # DETECT PETROPHYSICAL PARAMETERS
        # -------------------------------------------------

        st.write(
            "DEBUG PETRO DF:",
            list(
                st.session_state.get(
                    "petrophysics_df",
                    pd.DataFrame()
                ).columns
            )
        )
        
        petrophysical_parameters = [
            "VSH",
            "VCL",
            "PHI",
            "PHID",
            "PHIE",
            "POROSITY",
            "SW",
            "SWE",
            "SO",
            "SH",
            "PERMEABILITY",
            "K",
        ]

        # Normalize column names for reliable detection
        normalized_columns = {
            str(column).strip().upper(): column
            for column in df.columns
        }

        detected_petrophysical = [
            normalized_columns[parameter]
            for parameter in petrophysical_parameters
            if parameter in normalized_columns
        ]

        # -------------------------------------------------
        # PETROPHYSICAL SUMMARY
        # -------------------------------------------------

        if detected_petrophysical:

            st.markdown(
                "#### 🧮 Available Petrophysical Parameters"
            )

            st.write(
                ", ".join(detected_petrophysical)
            )

            # ---------------------------------------------
            # STATISTICAL SUMMARY
            # ---------------------------------------------

            petro_summary = []

            for column in detected_petrophysical:

                values = pd.to_numeric(
                    df[column],
                    errors="coerce",
                ).dropna()

                if not values.empty:

                    petro_summary.append(
                        {
                            "Parameter": column,
                            "Valid Values": f"{len(values):,}",
                            "Minimum": round(
                                values.min(),
                                4,
                            ),
                            "Maximum": round(
                                values.max(),
                                4,
                            ),
                            "Mean": round(
                                values.mean(),
                                4,
                            ),
                            "Median": round(
                                values.median(),
                                4,
                            ),
                        }
                    )

            if petro_summary:

                petro_summary_df = pd.DataFrame(
                    petro_summary
                )

                st.dataframe(
                    petro_summary_df,
                    use_container_width=True,
                    hide_index=True,
                )

            # ---------------------------------------------
            # PETROPHYSICAL INTERPRETATION
            # ---------------------------------------------

            st.markdown(
                "#### 📝 Petrophysical Interpretation"
            )

            interpretation_points = []

            if "VSH" in df.columns:

                vsh_values = pd.to_numeric(
                    df["VSH"],
                    errors="coerce",
                ).dropna()

                if not vsh_values.empty:

                    interpretation_points.append(
                        f"VSH values range from "
                        f"{vsh_values.min():.3f} to "
                        f"{vsh_values.max():.3f}, with a mean "
                        f"of {vsh_values.mean():.3f}."
                    )

                    if "PHIE" in df.columns:

                        phie_values = pd.to_numeric(
                            df["PHIE"],
                            errors="coerce",
                        )

                        phie_values = phie_values.replace(
                            [np.inf, -np.inf],
                            np.nan,
                        ).dropna()

                        if not phie_values.empty:

                            phie_min = phie_values.min()
                            phie_max = phie_values.max()
                            phie_mean = phie_values.mean()

                            negative_phie = int(
                                (phie_values < 0).sum()
                            )

                            above_one_phie = int(
                                (phie_values > 1).sum()
                            )

                            anomalous_phie = (
                                negative_phie
                                + above_one_phie
                            )

                            anomalous_percent = (
                                anomalous_phie
                                / len(phie_values)
                                * 100
                            )

                            interpretation_points.append(
                                f"PHIE values range from "
                                f"{phie_min:.3f} to "
                                f"{phie_max:.3f}, with a mean "
                                f"of {phie_mean:.3f}."
                            )

                            if anomalous_phie == 0:

                                interpretation_points.append(
                                    "PHIE quality check: all detected "
                                    "values fall within the expected "
                                    "0–1 range."
                                )

                            else:

                                interpretation_points.append(
                                    f"⚠️ PHIE quality check: "
                                    f"{anomalous_phie:,} values "
                                    f"({anomalous_percent:.2f}%) fall "
                                    f"outside the expected 0–1 range "
                                    f"({negative_phie:,} negative and "
                                    f"{above_one_phie:,} greater than 1). "
                                    f"These values should be reviewed "
                                    f"before final interpretation."
                                )

                    # -------------------------------------------------
                    # PHIE VS DEPTH VISUALIZATION
                    # -------------------------------------------------

                    st.markdown(
                        "##### 📈 Effective Porosity (PHIE) vs Depth"
                    )

                    phi_source_df = st.session_state.get(
                        "petrophysics_df",
                        df,
                    )

                    if (
                        depth_column is not None
                        and "PHIE" in phi_source_df.columns
                    ):

                        phi_plot_df = phi_source_df[
                            [depth_column, "PHIE"]
                        ].copy()

                        phi_plot_df[depth_column] = pd.to_numeric(
                            phi_plot_df[depth_column],
                            errors="coerce",
                        )

                        phi_plot_df["PHIE"] = pd.to_numeric(
                            phi_plot_df["PHIE"],
                            errors="coerce",
                        )

                        phi_plot_df = (
                            phi_plot_df
                            .replace(
                                [np.inf, -np.inf],
                                np.nan,
                            )
                            .dropna()
                            .sort_values(
                                depth_column
                            )
                        )

                        if not phi_plot_df.empty:

                            phi_fig = go.Figure()

                            phi_fig.add_trace(
                                go.Scatter(
                                    x=phi_plot_df["PHIE"],
                                    y=phi_plot_df[
                                        depth_column
                                    ],
                                    mode="lines",
                                    name="PHI",
                                    connectgaps=False,
                                )
                            )

                            phi_fig.update_layout(
                                title="PHI vs Depth",
                                xaxis_title="Effective Porosity (PHIE)",
                                yaxis_title=depth_column,
                                yaxis_autorange="reversed",
                                height=700,
                                margin={
                                    "l": 70,
                                    "r": 30,
                                    "t": 60,
                                    "b": 50,
                                },
                                hovermode="y unified",
                            )

                            st.plotly_chart(
                                phi_fig,
                                use_container_width=True,
                            )

                            st.session_state[
                                "report_phi_figure"
                            ] = phi_fig

                        else:

                            st.info(
                                "No valid PHI/depth values "
                                "were available for plotting."
                            )

                    elif depth_column is None:

                        st.info(
                            "A valid depth column is required "
                            "to generate the PHI vs Depth plot."
                        )

                    else:

                        st.info(
                            "Effective Porosity (PHIE) is not available "
                            "in the current petrophysical results."
                        )

            # ---------------------------------------------
            # PETROPHYSICAL NOTE
            # ---------------------------------------------

            st.markdown(
                "#### ⚠️ Interpretation Note"
            )

            st.caption(
                "Petrophysical parameters are summarized from "
                "the currently loaded dataset. Their geological "
                "significance depends on the selected equations, "
                "input logs, environmental corrections, cut-offs "
                "and interpretation assumptions."
            )

        else:

            st.info(
                "No recognized petrophysical parameters were "
                "detected. Run the Petrophysics module first "
                "or load a dataset containing calculated "
                "petrophysical parameters."
            )

        # =================================================
        # 4. WELL-LOG INTERPRETATION
        # =================================================

        st.markdown("---")

        st.markdown(
            "### 4️⃣ Well-Log Interpretation"
        )

        st.caption(
            "Automatic summary of the principal well-log "
            "curves available in the current dataset."
        )

        # -------------------------------------------------
        # LOG DETECTION
        # -------------------------------------------------

        log_groups = {
            "Gamma Ray": [
                "GR",
                "GAMMA",
                "GAMMARAY",
            ],
            "Bulk Density": [
                "RHOB",
                "RHOZ",
                "DENSITY",
            ],
            "Neutron Porosity": [
                "NPHI",
                "TNPH",
                "NPOR",
            ],
            "Photoelectric Factor": [
                "PEF",
                "PEFZ",
                "PE",
            ],
            "Sonic": [
                "DT",
                "DTC",
                "DTS",
                "SONIC",
            ],
            "Resistivity": [
                "RT",
                "ILD",
                "LLD",
                "LLS",
                "HRLA",
                "RESDEEP",
                "RESISTIVITY",
            ],
        }

        detected_logs = {}

        for log_type, possible_columns in log_groups.items():

            detected_column = next(
                (
                    column
                    for column in possible_columns
                    if column in df.columns
                ),
                None,
            )

            if detected_column is not None:
                detected_logs[log_type] = detected_column

        # -------------------------------------------------
        # DETECTED LOG SUMMARY
        # -------------------------------------------------

        if detected_logs:

            st.markdown(
                "#### 📊 Available Well Logs"
            )

            log_rows = []

            for log_type, column in detected_logs.items():

                values = pd.to_numeric(
                    df[column],
                    errors="coerce",
                ).dropna()

                if not values.empty:

                    log_rows.append(
                        {
                            "Log Type": log_type,
                            "Curve": column,
                            "Valid Values": f"{len(values):,}",
                            "Minimum": round(
                                values.min(),
                                4,
                            ),
                            "Maximum": round(
                                values.max(),
                                4,
                            ),
                            "Mean": round(
                                values.mean(),
                                4,
                            ),
                        }
                    )

            if log_rows:

                log_summary_df = pd.DataFrame(
                    log_rows
                )

                st.dataframe(
                    log_summary_df,
                    use_container_width=True,
                    hide_index=True,
                )

            # -------------------------------------------------
            # MULTI-TRACK WELL-LOG VISUALIZATION
            # -------------------------------------------------

            st.markdown(
                "#### 📈 Multi-Track Well-Log Visualization"
            )

            st.caption(
                "Interactive visualization of the detected "
                "well-log curves against depth."
            )

            # -------------------------------------------------
            # SELECT WELL WHEN MULTIPLE WELLS ARE AVAILABLE
            # -------------------------------------------------

            plot_df = df.copy()

            # Use well information only if the detected well column
            # still exists in the current plotting dataframe.
            current_well_column = (
                well_column
                if well_column is not None
                and well_column in plot_df.columns
                else None
            )

            if current_well_column is not None:

                available_wells = (
                    plot_df[current_well_column]
                    .dropna()
                    .astype(str)
                    .str.strip()
                    .unique()
                    .tolist()
                )

                available_wells = sorted(
                    available_wells
                )

                if len(available_wells) > 1:

                    selected_well = st.selectbox(
                        "Select well for log visualization",
                        options=available_wells,
                        key="report_log_well",
                    )

                    plot_df = plot_df[
                        plot_df[current_well_column]
                        .astype(str)
                        .str.strip()
                        == selected_well
                    ]

            # -------------------------------------------------
            # PREPARE DEPTH
            # -------------------------------------------------

            if depth_column is not None:

                plot_df[depth_column] = pd.to_numeric(
                    plot_df[depth_column],
                    errors="coerce",
                )

                plot_df = plot_df.dropna(
                    subset=[depth_column]
                )

                plot_df = plot_df.sort_values(
                    depth_column
                )

            # -------------------------------------------------
            # CREATE MULTI-TRACK FIGURE
            # -------------------------------------------------

            plot_logs = [
                (
                    "Gamma Ray",
                    "GR",
                    0,
                    200,
                ),
                (
                    "Bulk Density",
                    "RHOB",
                    1,
                    3.0,
                ),
                (
                    "Neutron Porosity",
                    "NPHI",
                    2,
                    1.0,
                ),
                (
                    "Photoelectric Factor",
                    "PEF",
                    3,
                    10,
                ),
                (
                    "Sonic",
                    "DT",
                    4,
                    None,
                ),
                (
                    "Resistivity",
                    "LLD",
                    5,
                    None,
                ),
            ]

            available_plot_logs = []

            for log_type, column_name, _, _ in plot_logs:

                if (
                    log_type in detected_logs
                    and detected_logs[log_type]
                    in plot_df.columns
                ):

                    actual_column = detected_logs[
                        log_type
                    ]

                    plot_df[actual_column] = pd.to_numeric(
                        plot_df[actual_column],
                        errors="coerce",
                    )

                    if plot_df[actual_column].notna().any():

                        available_plot_logs.append(
                            (
                                log_type,
                                actual_column,
                            )
                        )

            if (
                depth_column is not None
                and available_plot_logs
                and not plot_df.empty
            ):

                fig = go.Figure()

                track_count = len(
                    available_plot_logs
                )

                # -------------------------------------------------
                # ADD EACH LOG AS A SEPARATE TRACK
                # -------------------------------------------------

                for index, (
                    log_type,
                    actual_column,
                ) in enumerate(
                    available_plot_logs
                ):

                    domain_start = (
                        index / track_count
                    )

                    domain_end = (
                        (index + 1)
                        / track_count
                    )

                    fig.add_trace(
                        go.Scatter(
                            x=plot_df[
                                actual_column
                            ],
                            y=plot_df[
                                depth_column
                            ],
                            mode="lines",
                            name=(
                                f"{log_type} "
                                f"({actual_column})"
                            ),
                            xaxis=(
                                "x"
                                if index == 0
                                else f"x{index + 1}"
                            ),
                            yaxis="y",
                            connectgaps=False,
                        )
                    )

                    axis_name = (
                        "xaxis"
                        if index == 0
                        else f"xaxis{index + 1}"
                    )

                    fig.update_layout(
                        **{
                            axis_name: {
                                "domain": [
                                    domain_start + 0.005,
                                    domain_end - 0.005,
                                ],
                                "title": actual_column,
                                "anchor": "y",
                                "showgrid": True,
                            }
                        }
                    )

                # -------------------------------------------------
                # DEPTH AXIS
                # -------------------------------------------------

                fig.update_layout(
                    yaxis={
                        "title": depth_column,
                        "autorange": "reversed",
                        "showgrid": True,
                    },
                    height=800,
                    margin={
                        "l": 70,
                        "r": 30,
                        "t": 60,
                        "b": 50,
                    },
                    title="Well-Log Multi-Track Visualization",
                    showlegend=False,
                    hovermode="y unified",
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True,
                )

                # Store figure for future report export
                st.session_state[
                    "report_well_log_figure"
                ] = fig

            else:

                st.info(
                    "A multi-track well-log visualization "
                    "could not be generated because a valid "
                    "depth column or plottable log curves "
                    "were not available."
                )

            # -------------------------------------------------
            # LOG INTERPRETATION NOTES
            # -------------------------------------------------

            st.markdown(
                "#### 📝 Log Interpretation Summary"
            )

            interpretation_notes = []

            if "Gamma Ray" in detected_logs:

                interpretation_notes.append(
                    f"Gamma Ray ({detected_logs['Gamma Ray']}) "
                    "is available for shale/clay-content "
                    "assessment and lithological discrimination."
                )

            if "Bulk Density" in detected_logs:

                interpretation_notes.append(
                    f"Bulk Density ({detected_logs['Bulk Density']}) "
                    "is available for formation-density "
                    "assessment and density-porosity analysis."
                )

            if "Neutron Porosity" in detected_logs:

                interpretation_notes.append(
                    f"Neutron Porosity "
                    f"({detected_logs['Neutron Porosity']}) "
                    "is available for porosity evaluation "
                    "and comparison with density-derived porosity."
                )

            if "Photoelectric Factor" in detected_logs:

                interpretation_notes.append(
                    f"Photoelectric Factor "
                    f"({detected_logs['Photoelectric Factor']}) "
                    "is available for lithology/mineralogical "
                    "assessment."
                )

            if "Sonic" in detected_logs:

                interpretation_notes.append(
                    f"Sonic ({detected_logs['Sonic']}) "
                    "is available for acoustic-property "
                    "and porosity-related analysis."
                )

            if "Resistivity" in detected_logs:

                interpretation_notes.append(
                    f"Resistivity ({detected_logs['Resistivity']}) "
                    "is available for formation-fluid and "
                    "hydrocarbon-saturation analysis."
                )

            for note in interpretation_notes:

                st.markdown(
                    f"- {note}"
                )

            # -------------------------------------------------
            # INTERPRETATION LIMITATION
            # -------------------------------------------------

            st.markdown(
                "#### ⚠️ Interpretation Note"
            )

            st.caption(
                "The observations above describe the availability "
                "and potential analytical use of the detected logs. "
                "Detailed lithological, reservoir-quality and "
                "fluid interpretation should consider depth, "
                "calibration, environmental corrections, "
                "cut-offs and other supporting data."
            )

        else:

            st.info(
                "No standard well-log curves were detected "
                "in the current dataset."
            )

        # =================================================
        # 5. AI / ML RESULTS
        # =================================================

        st.markdown("---")

        st.markdown(
            "### 5️⃣ AI / ML Results"
        )

        st.caption(
            "Summary of machine-learning results available "
            "from the current analysis session."
        )

        # -------------------------------------------------
        # CHECK ML RESULTS
        # -------------------------------------------------

        ml_results = st.session_state.get(
            "ml_results",
            None,
        )

        ml_predictions = st.session_state.get(
            "ml_predictions",
            None,
        )

        ml_features = st.session_state.get(
            "ml_features",
            [],
        )

        ml_target = st.session_state.get(
            "ml_target",
            None,
        )

        # -------------------------------------------------
        # MODEL RESULTS
        # -------------------------------------------------

        if ml_results is not None and not ml_results.empty:

            st.markdown(
                "#### 🤖 Model Performance"
            )

            # ml_results is stored as a pandas DataFrame
            model_summary_df = ml_results.copy()

            # Standardize common column names for reporting
            rename_map = {}

            for col in model_summary_df.columns:

                col_lower = str(col).strip().lower()

                if col_lower in ["model", "model_name", "algorithm"]:
                    rename_map[col] = "Model"

                elif col_lower in ["r2", "r²", "r_2", "r2_score"]:
                    rename_map[col] = "R²"

                elif col_lower in ["rmse", "root_mean_squared_error"]:
                    rename_map[col] = "RMSE"

                elif col_lower in ["mae", "mean_absolute_error"]:
                    rename_map[col] = "MAE"

            model_summary_df = model_summary_df.rename(
                columns=rename_map
            )

            # Display the complete model-performance table
            st.dataframe(
                model_summary_df,
                use_container_width=True,
                hide_index=True,
            )

            # -------------------------------------------------
            # MODEL PERFORMANCE CHART
            # -------------------------------------------------

            if "Model" in model_summary_df.columns:

                metric_columns = [
                    col
                    for col in ["R²", "RMSE", "MAE"]
                    if col in model_summary_df.columns
                ]

                if metric_columns:

                    st.markdown(
                        "##### 📊 Model Performance Comparison"
                    )

                    chart_df = model_summary_df[
                        ["Model"] + metric_columns
                    ].copy()

                    for col in metric_columns:

                        chart_df[col] = pd.to_numeric(
                            chart_df[col],
                            errors="coerce",
                        )

                    chart_df = chart_df.dropna(
                        subset=metric_columns,
                        how="all",
                    )

                    if not chart_df.empty:

                        fig_model = go.Figure()

                        for metric in metric_columns:

                            fig_model.add_trace(
                                go.Bar(
                                    x=chart_df["Model"],
                                    y=chart_df[metric],
                                    name=metric,
                                )
                            )

                        fig_model.update_layout(
                            title="AI/ML Model Performance",
                            xaxis_title="Model",
                            yaxis_title="Metric Value",
                            barmode="group",
                            height=500,
                            margin={
                                "l": 60,
                                "r": 30,
                                "t": 60,
                                "b": 80,
                            },
                        )

                        st.plotly_chart(
                            fig_model,
                            use_container_width=True,
                        )

                        st.session_state[
                            "report_ml_performance_figure"
                        ] = fig_model

            # -------------------------------------------------
            # TARGET AND FEATURES
            # -------------------------------------------------

            st.markdown(
                "#### 🎯 ML Configuration"
            )

            ml_info_rows = [
                {
                    "Parameter": "Prediction Target",
                    "Value": (
                        ml_target
                        if ml_target
                        else "Not available"
                    ),
                },
                {
                    "Parameter": "Number of Features",
                    "Value": f"{len(ml_features):,}",
                },
            ]

            if ml_features:

                ml_info_rows.append(
                    {
                        "Parameter": "Features",
                        "Value": ", ".join(
                            ml_features
                        ),
                    }
                )

            ml_info_df = pd.DataFrame(
                ml_info_rows
            )

            st.dataframe(
                ml_info_df,
                use_container_width=True,
                hide_index=True,
            )

            # -------------------------------------------------
            # PREDICTION STATUS
            # -------------------------------------------------

            st.markdown(
                "#### 📈 Prediction Status"
            )

            if ml_predictions is not None:

                st.success(
                    "Model predictions are available "
                    "from the current AI/ML analysis."
                )

            else:

                st.info(
                    "No stored model predictions are "
                    "currently available."
                )

            # -------------------------------------------------
            # ACTUAL VS PREDICTED PHI
            # -------------------------------------------------

            if ml_predictions is not None:

                st.markdown(
                    "#### 🎯 Actual vs Predicted PHI"
                )

                try:

                    # Retrieve actual test values
                    ml_y_test = st.session_state.get(
                        "ml_y_test",
                        None,
                    )

                    actual_values = pd.Series(
                        ml_y_test
                    ).reset_index(
                        drop=True
                    )

                    # Handle different prediction formats
                    if isinstance(
                        ml_predictions,
                        dict,
                    ):

                        prediction_items = []

                        for model_name, predictions in (
                            ml_predictions.items()
                        ):

                            prediction_items.append(
                                (
                                    model_name,
                                    pd.Series(
                                        predictions
                                    ).reset_index(
                                        drop=True
                                    ),
                                )
                            )

                    else:

                        prediction_items = [
                            (
                                "Model Prediction",
                                pd.Series(
                                    ml_predictions
                                ).reset_index(
                                    drop=True
                                ),
                            )
                        ]

                    for (
                        model_name,
                        predicted_values,
                    ) in prediction_items:

                        n = min(
                            len(actual_values),
                            len(predicted_values),
                        )

                        if n == 0:
                            continue

                        actual_plot = pd.to_numeric(
                            actual_values.iloc[:n],
                            errors="coerce",
                        )

                        predicted_plot = pd.to_numeric(
                            predicted_values.iloc[:n],
                            errors="coerce",
                        )

                        comparison_df = pd.DataFrame(
                            {
                                "Actual": actual_plot,
                                "Predicted": predicted_plot,
                            }
                        ).replace(
                            [np.inf, -np.inf],
                            np.nan,
                        ).dropna()

                        if comparison_df.empty:
                            continue

                        fig_actual_pred = go.Figure()

                        fig_actual_pred.add_trace(
                            go.Scatter(
                                x=comparison_df["Actual"],
                                y=comparison_df["Predicted"],
                                mode="markers",
                                name=model_name,
                                marker={
                                    "size": 5,
                                    "opacity": 0.65,
                                },
                            )
                        )

                        min_value = min(
                            comparison_df["Actual"].min(),
                            comparison_df["Predicted"].min(),
                        )

                        max_value = max(
                            comparison_df["Actual"].max(),
                            comparison_df["Predicted"].max(),
                        )

                        fig_actual_pred.add_trace(
                            go.Scatter(
                                x=[
                                    min_value,
                                    max_value,
                                ],
                                y=[
                                    min_value,
                                    max_value,
                                ],
                                mode="lines",
                                name="1:1 Reference",
                            )
                        )

                        fig_actual_pred.update_layout(
                            title=(
                                f"Actual vs Predicted PHI — "
                                f"{model_name}"
                            ),
                            xaxis_title="Actual PHI",
                            yaxis_title="Predicted PHI",
                            height=550,
                            margin={
                                "l": 60,
                                "r": 30,
                                "t": 70,
                                "b": 60,
                            },
                        )

                        st.plotly_chart(
                            fig_actual_pred,
                            use_container_width=True,
                        )

                        st.session_state[
                            "report_actual_predicted_figure"
                        ] = fig_actual_pred

                        break

                except Exception as e:

                    st.info(
                        "Actual vs predicted PHI visualization "
                        f"could not be generated: {e}"
                    )
                
            # -------------------------------------------------
            # FEATURE IMPORTANCE
            # -------------------------------------------------

            feature_importance = st.session_state.get(
                "ml_feature_importance",
                None,
            )

            if feature_importance is not None:

                st.markdown(
                    "#### 🔍 Feature Importance"
                )

                try:

                    if isinstance(
                        feature_importance,
                        pd.DataFrame,
                    ):

                        st.dataframe(
                            feature_importance,
                            use_container_width=True,
                            hide_index=True,
                        )

                    elif isinstance(
                        feature_importance,
                        dict,
                    ):

                        importance_df = pd.DataFrame(
                            {
                                "Feature": list(
                                    feature_importance.keys()
                                ),
                                "Importance": list(
                                    feature_importance.values()
                                ),
                            }
                        )

                        importance_df = (
                            importance_df
                            .sort_values(
                                "Importance",
                                ascending=False,
                            )
                        )

                        st.dataframe(
                            importance_df,
                            use_container_width=True,
                            hide_index=True,
                        )

                except Exception:

                    st.info(
                        "Feature-importance results are "
                        "available but could not be displayed "
                        "automatically."
                    )

            # -------------------------------------------------
            # ML INTERPRETATION
            # -------------------------------------------------

            st.markdown(
                "#### 📝 AI/ML Interpretation"
            )

            st.markdown(
                "- Machine-learning models were evaluated "
                "using the available input features and "
                "selected prediction target."
            )

            st.markdown(
                "- R², RMSE and MAE provide complementary "
                "measures of predictive performance."
            )

            st.markdown(
                "- Feature-importance information can be used "
                "to identify the input logs contributing most "
                "to the model predictions."
            )

            st.caption(
                "Reported performance reflects the current "
                "training/test configuration and should be "
                "interpreted together with data quality, "
                "sample distribution and validation methodology."
            )

                # =================================================
        # 6. CONCLUSIONS AND KEY FINDINGS
        # =================================================

        st.markdown("---")

        st.markdown(
            "### 6️⃣ Conclusions & Key Findings"
        )

        st.caption(
            "Automatically generated synthesis of the principal "
            "findings derived from the current GeoAI Copilot analysis."
        )

        # -------------------------------------------------
        # DATASET FINDINGS
        # -------------------------------------------------

        st.markdown(
            "#### 📊 Dataset Findings"
        )

        dataset_finding = (
            f"The analyzed dataset contains **{len(df):,} rows** "
            f"and **{len(df.columns):,} columns**."
        )

        if wells:

            dataset_finding += (
                f" Data from **{len(wells):,} well(s)** "
                "were identified."
            )

        if depth_column is not None:

            dataset_finding += (
                f" The principal depth reference is "
                f"**{depth_column}**."
            )

        st.markdown(
            f"- {dataset_finding}"
        )

        # -------------------------------------------------
        # DATA QUALITY FINDINGS
        # -------------------------------------------------

        st.markdown(
            "#### 🩺 Data Quality Findings"
        )

        if completeness >= 95:

            quality_statement = (
                "The dataset shows a high overall level of "
                "data completeness."
            )

        elif completeness >= 80:

            quality_statement = (
                "The dataset shows generally usable completeness, "
                "although missing values should be reviewed."
            )

        else:

            quality_statement = (
                "The dataset contains substantial missing data "
                "that should be considered during interpretation."
            )

        st.markdown(
            f"- Overall completeness is **{completeness:.2f}%**, "
            f"with **{total_missing:,} missing cells**. "
            f"{quality_statement}"
        )

        if duplicate_rows == 0:

            st.markdown(
                "- **No duplicate rows** were identified in the "
                "current dataset."
            )

        else:

            st.markdown(
                f"- **{duplicate_rows:,} duplicate rows** were "
                "identified and should be reviewed."
            )

        # -------------------------------------------------
        # PETROPHYSICAL FINDINGS
        # -------------------------------------------------

        st.markdown(
            "#### 🧮 Petrophysical Findings"
        )

        petro_df = st.session_state.get(
            "petrophysics_df",
            df,
        )

        petro_findings = []

        for parameter in [
            "VSH",
            "PHID",
            "PHIE",
        ]:

            if parameter in petro_df.columns:

                values = pd.to_numeric(
                    petro_df[parameter],
                    errors="coerce",
                )

                values = values.replace(
                    [np.inf, -np.inf],
                    np.nan,
                ).dropna()

                if not values.empty:

                    petro_findings.append(
                        (
                            parameter,
                            len(values),
                            values.min(),
                            values.max(),
                            values.mean(),
                        )
                    )

        if petro_findings:

            for (
                parameter,
                valid_count,
                minimum,
                maximum,
                mean_value,
            ) in petro_findings:

                st.markdown(
                    f"- **{parameter}**: "
                    f"{valid_count:,} valid values; "
                    f"range **{minimum:.4f}–{maximum:.4f}**; "
                    f"mean **{mean_value:.4f}**."
                )

            if any(
                item[0] == "PHIE"
                for item in petro_findings
            ):

                phie_result = next(
                    item
                    for item in petro_findings
                    if item[0] == "PHIE"
                )

                st.markdown(
                    f"- Effective porosity (**PHIE**) has a mean "
                    f"value of approximately "
                    f"**{phie_result[4]:.4f}** "
                    f"({phie_result[4] * 100:.2f}% when expressed "
                    "as fractional porosity)."
                )

        elif detected_petrophysical:

            st.markdown(
                "- Recognized petrophysical parameters are "
                f"available: **{', '.join(detected_petrophysical)}**."
            )

        else:

            st.markdown(
                "- No calculated petrophysical parameters "
                "were available for interpretation."
            )

        # -------------------------------------------------
        # WELL-LOG FINDINGS
        # -------------------------------------------------

        st.markdown(
            "#### 📈 Well-Log Findings"
        )

        if detected_logs:

            detected_log_names = [
                f"{log_type} ({column})"
                for log_type, column
                in detected_logs.items()
            ]

            st.markdown(
                "- The dataset contains the following recognized "
                "well-log curves: "
                f"**{', '.join(detected_log_names)}**."
            )

        else:

            st.markdown(
                "- No standard well-log curves were detected."
            )

        # -------------------------------------------------
        # AI / ML FINDINGS
        # -------------------------------------------------

        st.markdown(
            "#### 🤖 AI/ML Findings"
        )

        if ml_results is not None and not ml_results.empty:

            st.markdown(
                "- AI/ML results are available from the current "
                "analysis session."
            )

            if ml_target:

                st.markdown(
                    f"- The prediction target is **{ml_target}** "
                    f"using **{len(ml_features):,} input feature(s)**."
                )

            # ---------------------------------------------
            # MODEL METRICS
            # ---------------------------------------------

            metric_map = {}

            for col in ml_results.columns:

                col_lower = str(col).strip().lower()

                if col_lower in [
                    "r2",
                    "r²",
                    "r2_score",
                    "r_2",
                ]:

                    metric_map["R²"] = col

                elif col_lower in [
                    "rmse",
                    "root_mean_squared_error",
                ]:

                    metric_map["RMSE"] = col

                elif col_lower in [
                    "mae",
                    "mean_absolute_error",
                ]:

                    metric_map["MAE"] = col

            model_column = None

            for col in ml_results.columns:

                if str(col).strip().lower() in [
                    "model",
                    "model_name",
                    "algorithm",
                ]:

                    model_column = col
                    break

            if model_column is not None:

                # R² summary
                if "R²" in metric_map:

                    metric_column = metric_map["R²"]

                    metric_values = pd.to_numeric(
                        ml_results[metric_column],
                        errors="coerce",
                    )

                    valid_metric = metric_values.dropna()

                    if not valid_metric.empty:

                        best_index = valid_metric.idxmax()

                        best_model = ml_results.loc[
                            best_index,
                            model_column,
                        ]

                        best_r2 = valid_metric.loc[
                            best_index
                        ]

                        st.markdown(
                            f"- The highest recorded **R²** "
                            f"is **{best_r2:.4f}**, associated "
                            f"with **{best_model}**."
                        )

                # RMSE summary
                if "RMSE" in metric_map:

                    metric_column = metric_map["RMSE"]

                    metric_values = pd.to_numeric(
                        ml_results[metric_column],
                        errors="coerce",
                    )

                    valid_metric = metric_values.dropna()

                    if not valid_metric.empty:

                        best_index = valid_metric.idxmin()

                        best_model = ml_results.loc[
                            best_index,
                            model_column,
                        ]

                        best_rmse = valid_metric.loc[
                            best_index
                        ]

                        st.markdown(
                            f"- The lowest recorded **RMSE** "
                            f"is **{best_rmse:.4f}**, associated "
                            f"with **{best_model}**."
                        )

            if ml_predictions is not None:

                st.markdown(
                    "- Model predictions are available for "
                    "the current analysis."
                )

            # ---------------------------------------------
            # FEATURE IMPORTANCE
            # ---------------------------------------------

            feature_importance = st.session_state.get(
                "ml_feature_importance",
                None,
            )

            if feature_importance is not None:

                try:

                    if isinstance(
                        feature_importance,
                        pd.DataFrame,
                    ):

                        importance_df = (
                            feature_importance.copy()
                        )

                    elif isinstance(
                        feature_importance,
                        dict,
                    ):

                        importance_df = pd.DataFrame(
                            {
                                "Feature": list(
                                    feature_importance.keys()
                                ),
                                "Importance": list(
                                    feature_importance.values()
                                ),
                            }
                        )

                    else:

                        importance_df = None

                    if (
                        importance_df is not None
                        and not importance_df.empty
                    ):

                        feature_column = None
                        importance_column = None

                        for col in importance_df.columns:

                            col_lower = (
                                str(col)
                                .strip()
                                .lower()
                            )

                            if col_lower in [
                                "feature",
                                "features",
                                "variable",
                            ]:

                                feature_column = col

                            elif col_lower in [
                                "importance",
                                "feature_importance",
                                "mean_importance",
                            ]:

                                importance_column = col

                        if (
                            feature_column is not None
                            and importance_column is not None
                        ):

                            importance_values = (
                                pd.to_numeric(
                                    importance_df[
                                        importance_column
                                    ],
                                    errors="coerce",
                                )
                            )

                            valid_importance = (
                                importance_df
                                .assign(
                                    _importance=
                                    importance_values
                                )
                                .dropna(
                                    subset=["_importance"]
                                )
                                .sort_values(
                                    "_importance",
                                    ascending=False,
                                )
                            )

                            if not valid_importance.empty:

                                top_features = (
                                    valid_importance
                                    .head(3)[
                                        feature_column
                                    ]
                                    .astype(str)
                                    .tolist()
                                )

                                st.markdown(
                                    "- The leading model input "
                                    "features by available "
                                    "feature-importance results "
                                    "include: "
                                    f"**{', '.join(top_features)}**."
                                )

                except Exception:

                    pass

        else:

            st.markdown(
                "- No AI/ML results were available at the "
                "time of report generation."
            )

        # -------------------------------------------------
        # OVERALL INTERPRETATION
        # -------------------------------------------------

        st.markdown(
            "#### 📝 Overall Interpretation"
        )

        interpretation_points = []

        if completeness >= 95:

            interpretation_points.append(
                "The dataset has a high overall completeness "
                "level, providing a strong basis for the "
                "subsequent analytical workflow."
            )

        else:

            interpretation_points.append(
                "Data completeness should be considered when "
                "interpreting petrophysical and machine-learning "
                "results."
            )

        if "PHIE" in petro_df.columns:

            interpretation_points.append(
                "Effective porosity (PHIE) was successfully "
                "calculated and incorporated into the "
                "petrophysical interpretation."
            )

        if detected_logs:

            interpretation_points.append(
                "Multiple conventional well-log measurements "
                "are available to support integrated "
                "petrophysical interpretation."
            )

        if ml_results is not None and not ml_results.empty:

            interpretation_points.append(
                "The available AI/ML results demonstrate that "
                "the current dataset can be used for "
                "data-driven prediction of the selected target."
            )

        for point in interpretation_points:

            st.markdown(
                f"- {point}"
            )

        # -------------------------------------------------
        # IMPORTANT LIMITATIONS
        # -------------------------------------------------

        st.markdown(
            "#### ⚠️ Important Limitations"
        )

        st.markdown(
            "- The conclusions are derived from the currently "
            "loaded dataset and the analytical configuration "
            "used in the current session."
        )

        st.markdown(
            "- Petrophysical values depend on the selected "
            "equations, input curves, cut-offs, environmental "
            "corrections and interpretation assumptions."
        )

        st.markdown(
            "- Missing values, anomalous measurements and "
            "outliers should be reviewed before final "
            "geological or reservoir interpretation."
        )

        st.markdown(
            "- AI/ML metrics reflect the current training, "
            "testing and preprocessing configuration and "
            "should not be interpreted independently of "
            "dataset characteristics."
        )

        st.markdown(
            "- Automated findings should be reviewed by a "
            "qualified geoscientist before being used for "
            "technical or operational decisions."
        )

        # -------------------------------------------------
        # REPORT COMPLETION
        # -------------------------------------------------

        st.markdown(
            "#### ✅ Report Summary"
        )

        st.success(
            "The GeoAI Copilot report has compiled the available "
            "dataset, quality-control, petrophysical, well-log "
            "and AI/ML findings into an integrated analytical "
            "summary."
        )

        # =================================================
        # PROFESSIONAL PDF EXPORT
        # =================================================

        st.markdown("---")

        st.markdown(
            "### 📄 Professional Report Export"
        )

        st.caption(
            "Generate a professional PDF report containing "
            "the current GeoAI Copilot analysis results."
        )

        if st.button(
            "📥 Generate Professional PDF Report",
            type="primary",
        ):

            try:

                pdf_path = os.path.join(
                    tempfile.gettempdir(),
                    "GeoAI_Copilot_Professional_Report.pdf",
                )

                create_professional_pdf_report(
                    pdf_path
                )

                with open(
                    pdf_path,
                    "rb",
                ) as pdf_file:

                    pdf_bytes = pdf_file.read()

                st.success(
                    "Professional PDF report generated successfully."
                )

                st.download_button(
                    label="⬇️ Download Professional PDF",
                    data=pdf_bytes,
                    file_name=(
                        "GeoAI_Copilot_Professional_Report.pdf"
                    ),
                    mime="application/pdf",
                )

            except Exception as e:

                st.error(
                    "The PDF report could not be generated."
                )

                st.exception(e)
