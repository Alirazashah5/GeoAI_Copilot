"""
geoai_copilot/ml_agent.py
-------------------------
Multi-agent framework for GeoAI Copilot.

Includes:
1. GeoscienceAgent: Domain evaluation of log physics, mineralogy, multi-well 
   correlations, and petrophysical cut-off evaluations (Gross, Net Reservoir, Net Pay).
2. MLAgent: Dataset readiness checks, hyperparameter advice, model performance diagnostics,
   and residual evaluation.
"""

import pandas as pd
import numpy as np


class GeoscienceAgent:
    """
    Agent responsible for petrophysical, lithological, multi-well correlation,
    and cut-off interpretation insights.
    """

    def __init__(self, name="GeoAgent"):
        self.name = name

    def evaluate_quality(self, df: pd.DataFrame) -> str:
        """
        Analyze dataset for geological log suitability.
        """
        logs = df.columns.tolist()
        key_logs = [l for l in ["GR", "RHOB", "NPHI", "RT", "DT", "PEFZ"] if l in logs]
        missing = [l for l in ["GR", "RHOB", "NPHI", "RT"] if l not in logs]

        insights = []
        if len(key_logs) >= 3:
            insights.append(f"✅ Key petrophysical curves detected: **{', '.join(key_logs)}**.")
        if missing:
            insights.append(f"⚠️ Missing critical curves for complete Archie analysis: **{', '.join(missing)}**.")

        if "DEPTH" in df.columns:
            depth_min, depth_max = df["DEPTH"].min(), df["DEPTH"].max()
            insights.append(f"📏 Logged Depth Interval: **{depth_min:,.2f} – {depth_max:,.2f}** units.")

        return "\n\n".join(insights)

    def interpret_petrophysics(self, df: pd.DataFrame) -> str:
        """
        Interpret calculated petrophysical parameters (VSH, PHIE, SW).
        """
        findings = []
        if "VSH" in df.columns:
            vsh_mean = df["VSH"].mean()
            if vsh_mean < 0.2:
                findings.append("🟩 **Clean Formation:** Low average shale volume (VSH < 20%). High reservoir potential.")
            elif vsh_mean > 0.5:
                findings.append("ff **Shaly Formation:** High shale volume (VSH > 50%). Permeability and effective porosity may be restricted.")
            else:
                findings.append("🟧 **Heterogeneous / Shaly-Sand Formation:** Moderate shale content (VSH 20–50%).")

        if "PHIE" in df.columns:
            phie_mean = df["PHIE"].mean()
            findings.append(f"📊 **Average Effective Porosity (PHIE):** {phie_mean:.1%}")

        if "SW" in df.columns:
            sw_mean = df["SW"].mean()
            sh_mean = 1.0 - sw_mean
            findings.append(f"💧 **Average Water Saturation (SW):** {sw_mean:.1%} | **Hydrocarbon Saturation (SH):** {sh_mean:.1%}")

        return "\n\n".join(findings) if findings else "No calculated petrophysical parameters available yet."

    def correlate_multi_wells(self, df: pd.DataFrame, well_col: str, depth_col: str, log_curve: str) -> pd.DataFrame:
        """
        Extract cross-well statistical correlation and depth range alignment across multiple wells.
        """
        wells = df[well_col].dropna().astype(str).unique()
        correlation_summary = []

        for well in wells:
            well_df = df[df[well_col].astype(str) == well].copy()
            well_df[depth_col] = pd.to_numeric(well_df[depth_col], errors="coerce")
            well_df[log_curve] = pd.to_numeric(well_df[log_curve], errors="coerce")

            valid_df = well_df.dropna(subset=[depth_col, log_curve])
            if valid_df.empty:
                continue

            min_d = valid_df[depth_col].min()
            max_d = valid_df[depth_col].max()
            mean_val = valid_df[log_curve].mean()
            std_val = valid_df[log_curve].std()

            correlation_summary.append({
                "Well": well,
                "Top Depth": round(min_d, 2),
                "Bottom Depth": round(max_d, 2),
                "Gross Thickness": round(max_d - min_d, 2),
                f"Mean {log_curve}": round(mean_val, 3),
                f"Std {log_curve}": round(std_val, 3)
            })

        return pd.DataFrame(correlation_summary)

    def evaluate_cutoffs(
        self,
        df: pd.DataFrame,
        well_col: str = None,
        vsh_cutoff: float = 0.40,
        phie_cutoff: float = 0.08,
        sw_cutoff: float = 0.50
    ) -> pd.DataFrame:
        """
        Perform Cut-Off Evaluation to compute Gross, Net Reservoir, and Net Pay thicknesses.
        """
        required = ["VSH", "PHIE", "SW"]
        for col in required:
            if col not in df.columns:
                raise ValueError(f"Column '{col}' is required for cut-off evaluation.")

        work_df = df.copy()
        for col in required + (["DEPTH"] if "DEPTH" in work_df.columns else []):
            work_df[col] = pd.to_numeric(work_df[col], errors="coerce")

        if "DEPTH" in work_df.columns:
            depth_step = work_df["DEPTH"].diff().abs().median()
            if pd.isna(depth_step) or depth_step == 0:
                depth_step = 0.1524  # Default 0.5 ft sampling rate
        else:
            depth_step = 1.0

        work_df["is_reservoir"] = (work_df["VSH"] <= vsh_cutoff) & (work_df["PHIE"] >= phie_cutoff)
        work_df["is_pay"] = work_df["is_reservoir"] & (work_df["SW"] <= sw_cutoff)

        if well_col and well_col in work_df.columns:
            wells = work_df[well_col].dropna().astype(str).unique()
        else:
            work_df["_SINGLE_WELL"] = "Single Well / Dataset"
            wells = ["_SINGLE_WELL"]
            well_col = "_SINGLE_WELL"

        cutoff_results = []
        for well in wells:
            w_df = work_df[work_df[well_col].astype(str) == well]
            valid_rows = w_df.dropna(subset=["VSH", "PHIE", "SW"])

            total_samples = len(valid_rows)
            reservoir_samples = valid_rows["is_reservoir"].sum()
            pay_samples = valid_rows["is_pay"].sum()

            gross_thickness = total_samples * depth_step
            net_reservoir = reservoir_samples * depth_step
            net_pay = pay_samples * depth_step

            net_to_gross = (net_reservoir / gross_thickness) if gross_thickness > 0 else 0
            pay_to_net = (net_pay / net_reservoir) if net_reservoir > 0 else 0

            avg_phi_pay = valid_rows.loc[valid_rows["is_pay"], "PHIE"].mean() if pay_samples > 0 else 0
            avg_sw_pay = valid_rows.loc[valid_rows["is_pay"], "SW"].mean() if pay_samples > 0 else 0

            cutoff_results.append({
                "Well": well,
                "Gross Thickness": round(gross_thickness, 2),
                "Net Reservoir (m)": round(net_reservoir, 2),
                "Net Pay (m)": round(net_pay, 2),
                "N/G Ratio": round(net_to_gross, 3),
                "Pay/Net Ratio": round(pay_to_net, 3),
                "Avg PHIE (Pay)": round(avg_phi_pay, 4),
                "Avg Sw (Pay)": round(avg_sw_pay, 4)
            })

        return pd.DataFrame(cutoff_results)


class MLAgent:
    """
    Agent responsible for model diagnostics, dataset readiness checks, and metric evaluations.
    """

    def __init__(self, name="MLAgent"):
        self.name = name

    def evaluate_readiness(self, df: pd.DataFrame, target: str, features: list) -> str:
        """
        Check dataset readiness for machine learning regression models.
        """
        check_results = []
        valid_rows = df[features + [target]].dropna().shape[0]
        total_rows = df.shape[0]
        ratio = (valid_rows / total_rows) * 100 if total_rows > 0 else 0

        check_results.append(f"📊 **Training Sample Count:** {valid_rows:,} / {total_rows:,} rows ({ratio:.1f}% usable without imputation).")

        if valid_rows < 100:
            check_results.append("⚠️ **Low Sample Density:** High risk of overfitting. Prefer cross-validated tree ensembles over neural networks.")
        else:
            check_results.append("✅ **Adequate Sample Size:** Suitable for Random Forest, XGBoost, and MLP architectures.")

        return "\n\n".join(check_results)

    def diagnose_model_performance(self, results_df: pd.DataFrame) -> str:
        """
        Provide diagnostic evaluation of trained regression models.
        """
        if results_df.empty:
            return "No trained models available for analysis."

        best_model = results_df.iloc[0]
        insights = [
            f"🏆 **Top-Performing Model:** {best_model['Model']} (R² = {best_model['R²']:.4f}, RMSE = {best_model['RMSE']:.4f})"
        ]

        if best_model['R²'] > 0.85:
            insights.append("🌟 **Strong Validation Performance:** The model shows a strong fit on the evaluated validation split. This does not by itself demonstrate generalization to other wells or formations.")
        elif best_model['R²'] > 0.60:
            insights.append("📈 **Moderate Fit:** Captures primary trend. Consider feature engineering (e.g., depth gradients or log ratios).")
        else:
            insights.append("⚠️️ **Weak Fit:** Check for non-linear log responses, high noise, or misaligned spatial markers.")

        if len(results_df) > 1:
            r2_spread = results_df.iloc[0]['R²'] - results_df.iloc[-1]['R²']
            if r2_spread > 0.2:
                insights.append(f"⚡ **High Model Variance:** Performance gap across models (R² spread = {r2_spread:.2f}). Tree ensembles outperform linear/ANN baseline.")

        return "\n\n".join(insights)