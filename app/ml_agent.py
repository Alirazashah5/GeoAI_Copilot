
"""
geoai_copilot/ml_agent.py
-------------------------
Multi-agent framework for GeoAI Copilot.

Includes:
1. GeoscienceAgent: Domain evaluation of log physics, mineralogy,
   multi-well correlations, and petrophysical cut-off evaluations
   (Gross, Net Reservoir, Net Pay).

2. MLAgent: Dataset readiness checks, model performance diagnostics,
   feature importance interpretation, and residual evaluation.
"""

import pandas as pd
import numpy as np


class GeoscienceAgent:
    """
    Agent responsible for petrophysical, lithological, multi-well
    correlation, and cut-off interpretation insights.
    """

    def __init__(self, name="GeoAgent"):
        self.name = name

    def evaluate_quality(self, df: pd.DataFrame) -> str:
        """Analyze dataset for geological log suitability."""

        logs = df.columns.tolist()

        key_logs = [
            l for l in ["GR", "RHOB", "NPHI", "RT", "DT", "PEFZ"]
            if l in logs
        ]

        missing = [
            l for l in ["GR", "RHOB", "NPHI", "RT"]
            if l not in logs
        ]

        insights = []

        if len(key_logs) >= 3:
            insights.append(
                f"✅ Key petrophysical curves detected: "
                f"**{', '.join(key_logs)}**."
            )

        if missing:
            insights.append(
                f"⚠️ Missing critical curves for complete Archie analysis: "
                f"**{', '.join(missing)}**."
            )

        if "DEPTH" in df.columns:
            depth_min = df["DEPTH"].min()
            depth_max = df["DEPTH"].max()

            insights.append(
                f"📏 Logged Depth Interval: **{depth_min:,.2f} – "
                f"{depth_max:,.2f}** units."
            )

        return "\n\n".join(insights)

    def interpret_petrophysics(self, df: pd.DataFrame) -> str:
        """Interpret calculated petrophysical parameters (VSH, PHIE, SW)."""

        findings = []

        if "VSH" in df.columns:
            vsh_mean = df["VSH"].mean()

            if vsh_mean < 0.2:
                findings.append(
                    "🟩 **Clean Formation:** Low average shale volume "
                    "(VSH < 20%). High reservoir potential."
                )

            elif vsh_mean > 0.5:
                findings.append(
                    "⚠️ **Shaly Formation:** High shale volume "
                    "(VSH > 50%). Permeability and effective porosity "
                    "may be restricted."
                )

            else:
                findings.append(
                    "🟧 **Heterogeneous / Shaly-Sand Formation:** "
                    "Moderate shale content (VSH 20–50%)."
                )

        if "PHIE" in df.columns:
            phie_mean = df["PHIE"].mean()

            findings.append(
                f"📊 **Average Effective Porosity (PHIE):** {phie_mean:.1%}"
            )

        if "SW" in df.columns:
            sw_mean = df["SW"].mean()
            sh_mean = 1.0 - sw_mean

            findings.append(
                f"💧 **Average Water Saturation (SW):** {sw_mean:.1%} | "
                f"**Hydrocarbon Saturation (SH):** {sh_mean:.1%}"
            )

        return (
            "\n\n".join(findings)
            if findings
            else "No calculated petrophysical parameters available yet."
        )

    def correlate_multi_wells(
        self,
        df: pd.DataFrame,
        well_col: str,
        depth_col: str,
        log_curve: str
    ) -> pd.DataFrame:
        """Extract cross-well statistical correlation and depth alignment."""

        wells = df[well_col].dropna().astype(str).unique()
        correlation_summary = []

        for well in wells:
            well_df = df[df[well_col].astype(str) == well].copy()

            well_df[depth_col] = pd.to_numeric(
                well_df[depth_col], errors="coerce"
            )

            well_df[log_curve] = pd.to_numeric(
                well_df[log_curve], errors="coerce"
            )

            valid_df = well_df.dropna(
                subset=[depth_col, log_curve]
            )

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
        Perform cut-off evaluation to compute Gross, Net Reservoir,
        and Net Pay thicknesses.
        """

        required = ["VSH", "PHIE", "SW"]

        for col in required:
            if col not in df.columns:
                raise ValueError(
                    f"Column '{col}' is required for cut-off evaluation."
                )

        work_df = df.copy()

        for col in required + (
            ["DEPTH"] if "DEPTH" in work_df.columns else []
        ):
            work_df[col] = pd.to_numeric(
                work_df[col], errors="coerce"
            )

        if "DEPTH" in work_df.columns:
            depth_step = work_df["DEPTH"].diff().abs().median()

            if pd.isna(depth_step) or depth_step == 0:
                depth_step = 0.1524
        else:
            depth_step = 1.0

        work_df["is_reservoir"] = (
            (work_df["VSH"] <= vsh_cutoff)
            & (work_df["PHIE"] >= phie_cutoff)
        )

        work_df["is_pay"] = (
            work_df["is_reservoir"]
            & (work_df["SW"] <= sw_cutoff)
        )

        if well_col and well_col in work_df.columns:
            wells = (
                work_df[well_col]
                .dropna()
                .astype(str)
                .unique()
            )
        else:
            work_df["_SINGLE_WELL"] = "Single Well / Dataset"
            wells = ["_SINGLE_WELL"]
            well_col = "_SINGLE_WELL"

        cutoff_results = []

        for well in wells:
            w_df = work_df[
                work_df[well_col].astype(str) == well
            ]

            valid_rows = w_df.dropna(
                subset=["VSH", "PHIE", "SW"]
            )

            total_samples = len(valid_rows)
            reservoir_samples = valid_rows["is_reservoir"].sum()
            pay_samples = valid_rows["is_pay"].sum()

            gross_thickness = total_samples * depth_step
            net_reservoir = reservoir_samples * depth_step
            net_pay = pay_samples * depth_step

            net_to_gross = (
                net_reservoir / gross_thickness
                if gross_thickness > 0 else 0
            )

            pay_to_net = (
                net_pay / net_reservoir
                if net_reservoir > 0 else 0
            )

            avg_phi_pay = (
                valid_rows.loc[
                    valid_rows["is_pay"], "PHIE"
                ].mean()
                if pay_samples > 0 else 0
            )

            avg_sw_pay = (
                valid_rows.loc[
                    valid_rows["is_pay"], "SW"
                ].mean()
                if pay_samples > 0 else 0
            )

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
    Agent responsible for model diagnostics, dataset readiness checks,
    feature importance interpretation, and metric evaluations.
    """

    def __init__(self, name="MLAgent"):
        self.name = name

    def evaluate_readiness(
        self,
        df: pd.DataFrame,
        target: str,
        features: list
    ) -> str:
        """Check dataset readiness for machine learning regression models."""

        check_results = []

        valid_rows = df[features + [target]].dropna().shape[0]
        total_rows = df.shape[0]

        ratio = (
            (valid_rows / total_rows) * 100
            if total_rows > 0 else 0
        )

        check_results.append(
            f"📊 **Training Sample Count:** {valid_rows:,} / "
            f"{total_rows:,} rows ({ratio:.1f}% usable without imputation)."
        )

        if valid_rows < 100:
            check_results.append(
                "⚠️ **Low Sample Density:** High risk of overfitting. "
                "Prefer cross-validated tree ensembles over neural networks."
            )
        else:
            check_results.append(
                "✅ **Adequate Sample Size:** Suitable for Random Forest, "
                "XGBoost, and MLP architectures."
            )

        return "\n\n".join(check_results)

    def diagnose_model_performance(
        self,
        results_df: pd.DataFrame
    ) -> str:
        """Provide diagnostic evaluation of trained regression models."""

        if results_df.empty:
            return "No trained models available for analysis."

        best_model = results_df.iloc[0]

        insights = [
            f"🏆 **Top-Performing Model:** {best_model['Model']} "
            f"(R² = {best_model['R²']:.4f}, "
            f"RMSE = {best_model['RMSE']:.4f})"
        ]

        if best_model["R²"] > 0.85:
            insights.append(
                "🌟 **Strong Validation Performance:** The model shows "
                "a strong fit on the evaluated validation split. This "
                "does not by itself demonstrate generalization to other "
                "wells or formations."
            )

        elif best_model["R²"] > 0.60:
            insights.append(
                "📈 **Moderate Fit:** Captures primary trend. Consider "
                "feature engineering (e.g., depth gradients or log ratios)."
            )

        else:
            insights.append(
                "⚠️ **Weak Fit:** Check for non-linear log responses, "
                "high noise, or misaligned spatial markers."
            )

        if len(results_df) > 1:
            r2_spread = (
                results_df.iloc[0]["R²"]
                - results_df.iloc[-1]["R²"]
            )

            if r2_spread > 0.2:
                insights.append(
                    f"⚡ **High Model Variance:** Performance gap across "
                    f"models (R² spread = {r2_spread:.2f}). "
                    f"Tree ensembles may outperform linear/ANN baselines."
                )

        return "\n\n".join(insights)

    # -------------------------------------------------
    # ML AGENT - FEATURE IMPORTANCE INTERPRETATION
    # -------------------------------------------------

    def interpret_feature_importance(
        self,
        feature_importance,
        top_n: int = 10
    ) -> str:
        """
        Interpret feature importance values from a trained ML model.

        Accepts:
        - Pandas DataFrame with Feature and Importance columns
        - Dictionary of feature importance values
        - Two-column array/list of feature and importance values
        """

        if feature_importance is None:
            return "No feature importance data available."

        try:
            if isinstance(feature_importance, pd.DataFrame):

                if feature_importance.empty:
                    return "No feature importance data available."

                if {"Feature", "Importance"}.issubset(
                    feature_importance.columns
                ):
                    importance_df = feature_importance[
                        ["Feature", "Importance"]
                    ].copy()

                else:
                    return (
                        "Feature importance DataFrame must contain "
                        "'Feature' and 'Importance' columns."
                    )

            elif isinstance(feature_importance, dict):

                importance_df = pd.DataFrame({
                    "Feature": list(feature_importance.keys()),
                    "Importance": list(feature_importance.values())
                })

            else:

                importance_df = pd.DataFrame(
                    feature_importance,
                    columns=["Feature", "Importance"]
                )

            importance_df["Importance"] = pd.to_numeric(
                importance_df["Importance"],
                errors="coerce"
            )

            importance_df = importance_df.dropna(
                subset=["Importance"]
            )

            if importance_df.empty:
                return "No valid numerical feature importance values found."

            importance_df = importance_df.sort_values(
                "Importance",
                ascending=False
            ).head(top_n)

            total_importance = importance_df["Importance"].sum()

            insights = [
                "### 🧠 Feature Importance Interpretation",
                "",
                "**Most influential model features:**"
            ]

            for _, row in importance_df.iterrows():

                percentage = (
                    row["Importance"] / total_importance * 100
                    if total_importance > 0 else 0
                )

                insights.append(
                    f"- **{row['Feature']}**: "
                    f"{row['Importance']:.4f} "
                    f"({percentage:.1f}%)"
                )

            insights.extend([
                "",
                "**ML Agent Recommendation:**",
                "Prioritize influential features when investigating "
                "model behaviour. Feature importance indicates model "
                "dependence, not necessarily geological causation."
            ])

            return "\n".join(insights)

        except (TypeError, ValueError, KeyError) as exc:

            return (
                "Unable to interpret feature importance data: "
                f"{exc}"
            )

    # -------------------------------------------------
    # ML AGENT - RESIDUAL DIAGNOSIS
    # -------------------------------------------------

    def diagnose_residuals(
        self,
        y_actual,
        y_prediction
    ) -> str:
        """
        Analyze regression residuals and provide diagnostic insights.

        Residual = Actual - Predicted.
        Positive residuals indicate underprediction.
        Negative residuals indicate overprediction.
        """

        # Convert inputs to NumPy arrays
        try:
            actual = np.asarray(
                y_actual, dtype=float
            ).ravel()

            predicted = np.asarray(
                y_prediction, dtype=float
            ).ravel()

        except (TypeError, ValueError):
            return (
                "⚠️ **Residual Diagnosis Unavailable:** "
                "Actual and predicted values must be numeric."
            )

        # Validate array lengths
        if actual.size != predicted.size:
            return (
                "⚠️ **Residual Diagnosis Unavailable:** "
                "Actual and predicted arrays have different lengths."
            )

        if actual.size == 0:
            return (
                "⚠️ No prediction data available for residual diagnosis."
            )

        # Remove NaN and infinite values
        valid_mask = (
            np.isfinite(actual)
            & np.isfinite(predicted)
        )

        actual = actual[valid_mask]
        predicted = predicted[valid_mask]

        if actual.size == 0:
            return "⚠️ No valid numerical observations available."

        if actual.size < 2:
            return "⚠️ At least two valid observations are required."

        # Calculate residuals
        residuals = actual - predicted
        absolute_residuals = np.abs(residuals)

        # Statistical metrics
        mean_residual = float(np.mean(residuals))
        median_residual = float(np.median(residuals))
        residual_std = float(np.std(residuals))
        mae = float(np.mean(absolute_residuals))
        rmse = float(np.sqrt(np.mean(residuals ** 2)))

        # R-squared
        ss_res = float(np.sum(residuals ** 2))

        ss_tot = float(
            np.sum((actual - np.mean(actual)) ** 2)
        )

        r2 = (
            1 - (ss_res / ss_tot)
            if ss_tot > 0 else np.nan
        )

        # Outlier analysis
        outlier_threshold = 3 * residual_std

        outlier_count = (
            int(
                np.sum(
                    np.abs(residuals - mean_residual)
                    > outlier_threshold
                )
            )
            if residual_std > 0 else 0
        )

        outlier_percentage = (
            (outlier_count / len(residuals)) * 100
        )

        # Begin diagnostic report
        insights = [
            "### 📊 Residual Statistics",
            f"- **Valid Observations:** {len(residuals):,}",
            f"- **Mean Residual (Bias):** {mean_residual:.4f}",
            f"- **Median Residual:** {median_residual:.4f}",
            f"- **Residual Standard Deviation:** {residual_std:.4f}",
            f"- **Mean Absolute Error (MAE):** {mae:.4f}",
            f"- **Root Mean Squared Error (RMSE):** {rmse:.4f}",
            (
                f"- **R² Score:** {r2:.4f}"
                if np.isfinite(r2)
                else "- **R² Score:** Undefined (constant actual values)"
            ),
            "",
            "### 🧠 ML Agent Interpretation",
        ]

        # Bias diagnosis
        bias_tolerance = max(
            1e-10,
            0.01 * np.std(actual)
        )

        if mean_residual > bias_tolerance:
            insights.append(
                "⚠️ **Underprediction Bias:** The model tends to predict "
                "values lower than the actual observations."
            )

        elif mean_residual < -bias_tolerance:
            insights.append(
                "⚠️ **Overprediction Bias:** The model tends to predict "
                "values higher than the actual observations."
            )

        else:
            insights.append(
                "✅ **Low Systematic Bias:** Mean residual is close to zero."
            )

        # Residual spread
        if residual_std == 0:
            insights.append(
                "✅ **Zero Residual Variation:** All residuals are identical."
            )

        elif rmse > 2 * mae:
            insights.append(
                "⚠️ **Large Error Variability:** Some observations have "
                "substantially larger errors than the typical prediction error."
            )

        else:
            insights.append(
                "✅ **Residual Spread:** Error magnitudes are reasonably "
                "consistent relative to their average."
            )

        # Outlier diagnosis
        insights.append(
            f"- **Potential Residual Outliers:** {outlier_count:,} "
            f"({outlier_percentage:.2f}%) using a 3-standard-deviation rule."
        )

        if outlier_percentage > 5:
            insights.append(
                "⚠️ Investigate extreme residuals for geological "
                "heterogeneity, anomalous log readings, or data-quality issues."
            )

        else:
            insights.append(
                "✅ No unusually high proportion of extreme residuals detected."
            )

        # Residual correlation with predictions
        if (
            np.std(predicted) > 0
            and np.std(residuals) > 0
        ):
            correlation = float(
                np.corrcoef(predicted, residuals)[0, 1]
            )

            if np.isfinite(correlation):
                insights.append(
                    f"- **Residual-Prediction Correlation:** {correlation:.4f}"
                )

                if abs(correlation) > 0.5:
                    insights.append(
                        "⚠️ Residuals show a strong relationship with "
                        "predicted values. Investigate possible systematic "
                        "model errors."
                    )

                else:
                    insights.append(
                        "✅ No strong linear relationship between residuals "
                        "and predicted values detected."
                    )

        insights.extend([
            "",
            "### 💡 Recommended Actions",
            "- Examine the residuals-versus-predicted plot for systematic patterns.",
            "- Investigate extreme residuals and anomalous geological intervals.",
            "- Consider feature engineering if systematic prediction errors remain.",
            "- Validate model performance on independent wells where possible.",
            "",
            "*Note: These diagnostics identify potential issues; they do not "
            "establish residual normality or prove model generalization.*",
        ])

        return "\n\n".join(insights)
