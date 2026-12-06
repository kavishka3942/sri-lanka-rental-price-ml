"""Generate submission-ready reports/final_report.pdf and slides/presentation.pdf from verified artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = ROOT / "artifacts"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
SLIDES = ROOT / "slides"


def _load_verified_data() -> dict:
    validation = json.loads((REPORTS / "data_validation_report.json").read_text(encoding="utf-8"))
    metadata = json.loads((ARTIFACTS / "model_metadata.json").read_text(encoding="utf-8"))
    metrics = json.loads((ARTIFACTS / "metrics.json").read_text(encoding="utf-8"))
    segments = json.loads((REPORTS / "segment_evaluation.json").read_text(encoding="utf-8"))
    temporal = json.loads((REPORTS / "temporal_evaluation.json").read_text(encoding="utf-8"))
    comp_df = pd.read_csv(REPORTS / "model_comparison.csv")
    return {
        "validation": validation,
        "metadata": metadata,
        "metrics": metrics,
        "segments": segments,
        "temporal": temporal,
        "comp_df": comp_df,
    }


def _new_fixed_axes(fig: plt.Figure, rect: list[float]) -> plt.Axes:
    ax = fig.add_axes(rect)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")
    return ax


def _add_report_page_text(
    pdf: PdfPages,
    title: str,
    subtitle: str,
    sections: list[tuple[str, list[str]]],
    footer: str,
) -> None:
    fig = plt.figure(figsize=(8.27, 11.69))  # A4 portrait
    ax = _new_fixed_axes(fig, [0.07, 0.05, 0.86, 0.90])

    y = 0.98
    ax.text(0.0, y, title, fontsize=16, fontweight="bold", color="#0f172a", va="top", transform=ax.transAxes)
    y -= 0.036
    ax.text(0.0, y, subtitle, fontsize=9.8, color="#0f766e", fontweight="bold", va="top", transform=ax.transAxes)
    y -= 0.022
    ax.plot([0.0, 1.0], [y, y], color="#cbd5e1", linewidth=1.0, transform=ax.transAxes)
    y -= 0.028

    for heading, lines in sections:
        ax.text(0.0, y, heading, fontsize=11.5, fontweight="bold", color="#1e293b", va="top", transform=ax.transAxes)
        y -= 0.026
        for line in lines:
            ax.text(
                0.015,
                y,
                line,
                fontsize=9.1,
                color="#334155",
                va="top",
                linespacing=1.35,
                transform=ax.transAxes,
            )
            n_lines = line.count("\n") + 1
            y -= 0.020 * n_lines + 0.008
        y -= 0.014

    fig.text(0.07, 0.025, footer, fontsize=8, color="#64748b")
    pdf.savefig(fig)
    plt.close(fig)


def build_final_report_pdf(data: dict, dataset_url: str, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    val = data["validation"]
    summary = val["summary"]
    target_dist = val["target_distribution_validated"]
    meta = data["metadata"]
    seg = data["segments"]
    temp = data["temporal"]
    comp_df: pd.DataFrame = data["comp_df"]

    live_app = "https://sri-lanka-rental-price-ml.vercel.app"
    live_api_docs = "https://rental-api-xnwsm3tr5q-el.a.run.app/docs"
    repo_url = "https://github.com/kavishka3942/sri-lanka-rental-price-ml"

    with PdfPages(output_path) as pdf:
        # Page 1: Title, Links, Problem Statement, Dataset & Leakage
        _add_report_page_text(
            pdf,
            title="Sri Lankan Residential Rental Price Prediction",
            subtitle="CM3720 Machine Learning — Continuous Assessment Implementation Report",
            sections=[
                (
                    "1. Project Links & Provenance",
                    [
                        f"• Live Web Application (Vercel): {live_app}",
                        f"• Live FastAPI Documentation (Cloud Run): {live_api_docs}",
                        f"• Public GitHub Repository: {repo_url}",
                        f"• Published Dataset URL: {dataset_url}",
                        f"• MLflow Experiment / Run ID: sri-lanka-rental-price-prediction / {meta['mlflow_run_id']}",
                        f"• Registered Model: {meta['model_name']} (Version {meta['model_version']}, schema={meta['schema_version']})",
                    ],
                ),
                (
                    "2. Problem Statement & Sri Lankan Relevance",
                    [
                        "• Task: Supervised regression estimating monthly asking rent (monthly_rent_lkr) from property\n"
                        "  type, district, suburb/location, furnishing status, room counts, floor/land size, lease terms,\n"
                        "  and 44 binary amenities.",
                        "• Local Context: Rental pricing across Colombo, Gampaha, Kandy, Kalutara, and regional hubs\n"
                        "  exhibits strong non-linear interactions and severe right-skew (median LKR 110,000 vs\n"
                        "  mean LKR 283,897; max LKR 21,580,000). Models train on log1p(rent) and invert via expm1.",
                    ],
                ),
                (
                    "3. Dataset Audit, Leakage Prevention & Preprocessing",
                    [
                        "• Sources: ikman_category (24,708), lankapropertyweb (7,403), and ikman.lk (2,362) across\n"
                        "  25 Sri Lankan districts and 1,529 unique normalized locations.",
                        f"• Validation: Loaded {summary['raw_rows']:,} rows x {summary['raw_columns']} columns; removed {summary['exact_feature_duplicates_removed']:,}\n"
                        f"  exact feature-set duplicates -> {summary['validated_rows']:,} distinct listings in {summary['unique_near_dup_groups']:,} near-duplicate groups.",
                        f"• Target Integrity: Verified max |log1p(monthly_rent_lkr) - log_monthly_rent_lkr| = {summary['max_log_target_diff']:.1f}.\n"
                        "  Target, log target, and IDs (record_id, listing_id, source_file) are strictly excluded.",
                        "• Inference Parity: Excluded non-API fields (has_description, description_length,\n"
                        "  feature_anomaly_count, posted_year, posted_month) and derived amenity_count identically.",
                        "• Grouped Split: StratifiedGroupKFold (80/20: 27,578 train pool / 6,895 untouched test, 3-fold\n"
                        "  CV, random_state=42) grouped on near_dup_group_id guarantees zero listing leakage.",
                        f"• Target Quantiles (LKR): min={target_dist['min']:,.0f}, p25={target_dist['p25']:,.0f}, "
                        f"median={target_dist['median']:,.0f}, p95={target_dist['p95']:,.0f}, max={target_dist['max']:,.0f}.",
                    ],
                ),
            ],
            footer="CM3720 Machine Learning | Page 1 of 4",
        )

        # Page 2: Model Comparison Table + Model Comparison Figure
        fig = plt.figure(figsize=(8.27, 11.69))
        ax_top = _new_fixed_axes(fig, [0.06, 0.52, 0.88, 0.43])
        ax_top.text(0.0, 0.98, "4. Model Selection, Hyperparameter Tuning & Comparison", fontsize=13.5, fontweight="bold", color="#0f172a", va="top", transform=ax_top.transAxes)
        ax_top.text(
            0.0,
            0.91,
            "All 8 MLflow runs evaluated on the identical 6,895-row untouched test set (expm1 LKR space):",
            fontsize=9.2,
            color="#334155",
            va="top",
            transform=ax_top.transAxes,
        )

        table_data = []
        for _, r in comp_df.iterrows():
            table_data.append(
                [
                    r["run_name"],
                    f"{r['cv_rmse_mean']:.4f}",
                    f"{r['test_mae_lkr']:,.0f}",
                    f"{r['test_rmse_lkr']:,.0f}",
                    f"{r['test_median_ae_lkr']:,.0f}",
                    f"{r['test_rmsle']:.4f}",
                    f"{r['test_r2']:.3f}",
                    f"{r['prediction_latency_ms']:.2f}",
                ]
            )
        col_labels = ["MLflow Run", "CV RMSE", "MAE (LKR)", "RMSE (LKR)", "Med AE", "RMSLE", "R2", "Lat(ms)"]
        col_widths = [0.29, 0.095, 0.115, 0.125, 0.105, 0.09, 0.095, 0.085]
        tbl = ax_top.table(
            cellText=table_data,
            colLabels=col_labels,
            colWidths=col_widths,
            loc="center",
            cellLoc="right",
            colLoc="center",
            bbox=[0.0, 0.25, 1.0, 0.60],
        )
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(7.5)
        for (row_i, col_i), cell in tbl.get_celld().items():
            if col_i == 0 and row_i > 0:
                cell._loc = "left"
            if row_i == 0:
                cell.set_facecolor("#0f766e")
                cell.set_text_props(color="white", fontweight="bold")
            elif row_i == len(table_data):
                cell.set_facecolor("#ecfdf5")
            cell.set_edgecolor("#cbd5e1")

        ax_top.text(
            0.0,
            0.20,
            "• Selection Justification: catboost-tuned-v1 (20-trial random search; depth=10, lr=0.08, l2_leaf_reg=10,\n"
            "  834 trees) encodes 1,529 Sri Lankan locations natively in a compact 10.38 MB .cbm model (3.89 ms\n"
            "  latency) vs Extra Trees (229 MB) or multi-model voting. Ridge failed (R2=-201.7) due to log-linear\n"
            "  extrapolation exploding under expm1. Source ablation (-0.00975 CV RMSE) was excluded to avoid portal bias.",
            fontsize=8.6,
            color="#334155",
            va="top",
            linespacing=1.35,
            transform=ax_top.transAxes,
        )

        ax_img = fig.add_axes([0.06, 0.07, 0.88, 0.42])
        ax_img.axis("off")
        ax_img.imshow(mpimg.imread(FIGURES / "model_comparison.png"))
        fig.text(0.07, 0.025, "CM3720 Machine Learning | Page 2 of 4", fontsize=8, color="#64748b")
        pdf.savefig(fig)
        plt.close(fig)

        # Page 3: Diagnostic Plots (Actual vs Predicted, Residuals, Feature Importance, Segment Stability)
        fig = plt.figure(figsize=(8.27, 11.69))
        fig.suptitle("5. Diagnostic Plots, Error Slices & Temporal Drift", fontsize=13.5, fontweight="bold", color="#0f172a", y=0.96)
        plot_specs = [
            ([0.06, 0.53, 0.43, 0.37], FIGURES / "actual_vs_predicted.png"),
            ([0.52, 0.53, 0.43, 0.37], FIGURES / "residual_plot.png"),
            ([0.06, 0.13, 0.43, 0.36], FIGURES / "feature_importance.png"),
            ([0.52, 0.13, 0.43, 0.36], FIGURES / "segment_stability.png"),
        ]
        for rect, img_path in plot_specs:
            ax = fig.add_axes(rect)
            ax.axis("off")
            ax.imshow(mpimg.imread(img_path))

        fig.text(
            0.07,
            0.06,
            f"Slice Median AE: House=LKR {seg['by_property_type']['House']['median_ae_lkr']:,.0f}, "
            f"Apartment=LKR {seg['by_property_type']['Apartment']['median_ae_lkr']:,.0f}, "
            f"Colombo=LKR {seg['by_district']['Colombo']['median_ae_lkr']:,.0f}, "
            f"Gampaha=LKR {seg['by_district']['Gampaha']['median_ae_lkr']:,.0f}.\n"
            f"Temporal 2026 Holdout (n={temp['test_rows_2026']:,} trained on {temp['train_rows_pre_2026']:,} pre-2026 rows): "
            f"MAE=LKR {temp['test_mae_lkr']:,.0f}, Median AE=LKR {temp['test_median_ae_lkr']:,.0f}.",
            fontsize=8.5,
            color="#334155",
        )
        fig.text(0.07, 0.025, "CM3720 Machine Learning | Page 3 of 4", fontsize=8, color="#64748b")
        pdf.savefig(fig)
        plt.close(fig)

        # Page 4: Architecture, Deployment, Limitations & Future Improvements
        _add_report_page_text(
            pdf,
            title="6. System Architecture, Deployment & Limitations",
            subtitle="Production FastAPI on Google Cloud Run + React/Vite UI on Vercel",
            sections=[
                (
                    "6.1 Deployed Architecture & Verification",
                    [
                        "• Experiment Tracking & Provenance: MLflow server backed by Amazon S3 stores parameters,\n"
                        "  metrics, schemas, plots, and registered model artifacts. Production inference does NOT\n"
                        "  contact MLflow or AWS S3 at request time.",
                        f"• Backend (Google Cloud Run): Containerized FastAPI (Dockerfile, Python 3.12-slim) serving\n"
                        f"  GET /health, GET /model-info, and POST /predict with Pydantic validation and CORS\n"
                        f"  restricted to {live_app}. Verified 17/17 automated pytest checks.",
                        f"• Frontend (Vercel): Responsive React/Vite application at {live_app}\n"
                        "  reading VITE_API_BASE_URL, offering Sri Lankan presets, 44 amenities, and validation.",
                    ],
                ),
                (
                    "6.2 Honest Limitations",
                    [
                        "• Asking vs. Negotiated Rent: Online ads state asking prices, which may exceed final rent.",
                        "• Geographic & Portal Bias: Colombo accounts for 21,296 of 34,473 validated rows; all 7,403\n"
                        "  lankapropertyweb listings report district='unknown' and skew toward higher-value homes.",
                        "• Zero-vs-Missing Conflation: Zero values in land_perches, floor_number, and deposit\n"
                        "  months combine genuine zeros with unreported portal fields.",
                        "• Macro Inflation & Rare Categories: 2026 holdout MAE rises to LKR 153,430 due to market\n"
                        "  drift; commercial Buildings (MAE LKR 406,292) & rare categories inflate overall RMSE.",
                        "• Estimates Only: Outputs are statistical estimates, not formal property valuations.",
                    ],
                ),
                (
                    "6.3 Future Improvements",
                    [
                        "• Add latitude/longitude and distances to transport hubs, schools, and business districts.",
                        "• Incorporate time/inflation indexing and periodic automated retraining with drift alerts.",
                        "• Train separate residential vs. commercial models and expose SHAP feature explanations.",
                    ],
                ),
            ],
            footer="CM3720 Machine Learning | Page 4 of 4",
        )


def build_presentation_pdf(data: dict, dataset_url: str, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary = data["validation"]["summary"]
    meta = data["metadata"]
    seg = data["segments"]
    comp_df: pd.DataFrame = data["comp_df"]

    live_app = "https://sri-lanka-rental-price-ml.vercel.app"
    live_api_docs = "https://rental-api-xnwsm3tr5q-el.a.run.app/docs"

    with PdfPages(output_path) as pdf:
        def _slide_base(slide_num: int, title: str, tag: str):
            fig = plt.figure(figsize=(13.333, 7.5))  # 16:9 widescreen
            ax = _new_fixed_axes(fig, [0.05, 0.06, 0.90, 0.86])
            ax.text(0.0, 0.98, tag.upper(), fontsize=10, fontweight="bold", color="#0f766e", va="top", transform=ax.transAxes)
            ax.text(0.0, 0.93, title, fontsize=22, fontweight="bold", color="#0f172a", va="top", transform=ax.transAxes)
            ax.plot([0.0, 1.0], [0.85, 0.85], color="#cbd5e1", linewidth=1.2, transform=ax.transAxes)
            fig.text(
                0.05,
                0.025,
                f"CM3720 Machine Learning  |  Sri Lankan Rental Price Prediction  |  Slide {slide_num}/5",
                fontsize=9.5,
                color="#64748b",
            )
            return fig, ax

        # Slide 1: Problem & Sri Lankan Context
        fig, ax = _slide_base(1, "Sri Lankan Residential Rental Price Prediction", "Overview & Local Context")
        ax.text(
            0.0,
            0.79,
            "Problem Statement\n"
            "• Predict monthly asking rent (LKR) from Sri Lankan listing attributes: district, suburb,\n"
            "  property type, furnishing, bedrooms/bathrooms, floor area, land perches, lease terms, & 44 amenities.\n\n"
            "Why It Matters in Sri Lanka\n"
            "• Rental prices vary non-linearly across Colombo, Gampaha, Kandy, Kalutara, and regional hubs.\n"
            "• Helps tenants benchmark listings, landlords price competitively, and platforms flag outliers.\n\n"
            "Key Modeling Decision\n"
            "• Strong right-skew (min LKR 3,000 | median LKR 110,000 | max LKR 21,580,000).\n"
            "• Models train on log1p(monthly_rent_lkr) and convert back to LKR via expm1.",
            fontsize=14,
            color="#1e293b",
            va="top",
            linespacing=1.55,
            transform=ax.transAxes,
        )
        pdf.savefig(fig)
        plt.close(fig)

        # Slide 2: Dataset & Leakage Prevention
        fig, ax = _slide_base(2, "Dataset Audit, Leakage Guards & Reproducible Split", "Data Engineering")
        ax.text(
            0.0,
            0.79,
            "Dataset Scope (rental-features-v1)\n"
            "• Combined Sri Lankan portals: ikman_category (24,708), lankapropertyweb (7,403), ikman.lk (2,362).\n"
            f"• {summary['raw_rows']:,} pre-cleaned rows -> removed {summary['exact_feature_duplicates_removed']:,} exact feature duplicates -> {summary['validated_rows']:,} unique listings.\n"
            "• Covers 25 districts and 1,529 unique suburbs/locations.\n\n"
            "Strict Leakage Prevention\n"
            "• Target leakage blocked: log_monthly_rent_lkr (identical to log1p(target)) never enters X.\n"
            "• Identifier leakage blocked: record_id, listing_id, source_file excluded.\n"
            "• Inference parity: excluded description_length, feature_anomaly_count, posted_year/month, and source.\n"
            "• Grouped split: StratifiedGroupKFold (80/20: 27,578 train / 6,895 untouched test, 3-fold CV)\n"
            f"  on {summary['unique_near_dup_groups']:,} near-duplicate groups guarantees zero listing overlap across splits.",
            fontsize=13.5,
            color="#1e293b",
            va="top",
            linespacing=1.5,
            transform=ax.transAxes,
        )
        pdf.savefig(fig)
        plt.close(fig)

        # Slide 3: Model Experiments, Tuning & Selection
        fig, ax = _slide_base(3, "Model Comparison, CatBoost Tuning & MLflow Provenance", "Modeling & Results")
        rows = []
        for _, r in comp_df.iterrows():
            rows.append(
                [
                    r["run_name"],
                    f"{r['cv_rmse_mean']:.4f}",
                    f"{r['test_mae_lkr']:,.0f}",
                    f"{r['test_median_ae_lkr']:,.0f}",
                    f"{r['test_rmsle']:.4f}",
                    f"{r['test_r2']:.3f}",
                ]
            )
        tbl = ax.table(
            cellText=rows,
            colLabels=["MLflow Run", "CV RMSE", "Test MAE", "Median AE", "RMSLE", "R2"],
            colWidths=[0.34, 0.125, 0.145, 0.14, 0.12, 0.13],
            cellLoc="right",
            colLoc="center",
            bbox=[0.0, 0.34, 0.56, 0.46],
        )
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(9.0)
        for (ri, ci), cell in tbl.get_celld().items():
            if ci == 0 and ri > 0:
                cell._loc = "left"
            if ri == 0:
                cell.set_facecolor("#0f766e")
                cell.set_text_props(color="white", fontweight="bold")
            elif ri == len(rows):
                cell.set_facecolor("#ecfdf5")
            cell.set_edgecolor("#cbd5e1")

        ax.text(
            0.0,
            0.27,
            "• 20-trial random search selected depth=10, lr=0.08, l2_leaf_reg=10 (834 trees).\n"
            "• Selected CatBoost: 10.38 MB single artifact, 3.89 ms latency, native string locations.\n"
            f"• Tracked in MLflow + S3 (Run ID: {meta['mlflow_run_id'][:12]}...).",
            fontsize=12.0,
            color="#1e293b",
            va="top",
            linespacing=1.5,
            transform=ax.transAxes,
        )
        ax_img = fig.add_axes([0.58, 0.12, 0.38, 0.66])
        ax_img.axis("off")
        ax_img.imshow(mpimg.imread(FIGURES / "model_comparison.png"))
        pdf.savefig(fig)
        plt.close(fig)

        # Slide 4: Error Slices & Feature Importance
        fig, ax = _slide_base(4, "Feature Drivers, Segment Stability & Drift Analysis", "Evaluation")
        ax_left = fig.add_axes([0.05, 0.22, 0.44, 0.56])
        ax_left.axis("off")
        ax_left.imshow(mpimg.imread(FIGURES / "feature_importance.png"))

        ax_right = fig.add_axes([0.51, 0.22, 0.44, 0.56])
        ax_right.axis("off")
        ax_right.imshow(mpimg.imread(FIGURES / "segment_stability.png"))

        ax.text(
            0.0,
            0.14,
            "• Top drivers: floor_area_sqft, property_type, district, location, bathrooms.\n"
            f"• Residential accuracy: House Median AE = LKR {seg['by_property_type']['House']['median_ae_lkr']:,.0f} | "
            f"Apartment Median AE = LKR {seg['by_property_type']['Apartment']['median_ae_lkr']:,.0f} | "
            f"2026 Holdout MAE = LKR {data['temporal']['test_mae_lkr']:,.0f}.",
            fontsize=12.2,
            color="#1e293b",
            va="top",
            linespacing=1.45,
            transform=ax.transAxes,
        )
        pdf.savefig(fig)
        plt.close(fig)

        # Slide 5: Production Architecture, Live Deployment & Limitations
        fig, ax = _slide_base(5, "Live Public Deployment, Architecture & Limitations", "Production System")
        ax.text(
            0.0,
            0.79,
            "Production Architecture\n"
            "• Experiment Provenance: MLflow server + Amazon S3 store all runs, metrics, and plots.\n"
            "• Backend: FastAPI + CatBoost (.cbm) in Docker on Google Cloud Run (17/17 pytest tests passing).\n"
            "• Frontend: Responsive React/Vite UI on Vercel with strict CORS & Pydantic validation.\n\n"
            "Verified Public URLs\n"
            f"• Web App (Vercel): {live_app}\n"
            f"• API Docs (Cloud Run): {live_api_docs}\n"
            f"• Dataset: {dataset_url}\n\n"
            "Honest Limitations & Future Work\n"
            "• Asking vs. negotiated rent, Colombo/portal skew, numeric zero conflation, and inflation drift.\n"
            "• Future: geolocation features, inflation indexing, SHAP explanations, and prediction intervals.",
            fontsize=13.2,
            color="#1e293b",
            va="top",
            linespacing=1.5,
            transform=ax.transAxes,
        )
        pdf.savefig(fig)
        plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build final_report.pdf and presentation.pdf from verified results.")
    parser.add_argument("--dataset-url", default="PENDING_PUBLICATION (insert Kaggle/Hugging Face URL)")
    args = parser.parse_args()

    data = _load_verified_data()
    build_final_report_pdf(data, args.dataset_url, REPORTS / "final_report.pdf")
    build_presentation_pdf(data, args.dataset_url, SLIDES / "presentation.pdf")
    print("Generated:", REPORTS / "final_report.pdf")
    print("Generated:", SLIDES / "presentation.pdf")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
