"""TabSynth Analytics user interface for dataset preparation and synthetic data workflows."""

import os
import sys
import logging

# Ensure repository root is on sys.path for direct Streamlit execution
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# Force-evict cached local app modules from sys.modules during Streamlit hot reload
# This ensures that whenever main.py re-runs, the newest module code on disk is imported
for _mod in list(sys.modules.keys()):
    if _mod in (
        "app",
        "app.styles",
        "app.components",
        "app.components.theme",
        "app.components.cards",
        "app.api_client",
    ):
        sys.modules.pop(_mod, None)

import glob
import time
import textwrap
from typing import Dict, Any, List, Optional
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from api.config import settings
from api.db.repositories import DatasetRepository, ModelRepository, JobRepository, ExperimentRepository
from api.services.dataset_service import DatasetService
from api.services.model_service import ModelService
from api.services.generation_service import GenerationService
from api.services.evaluation_service import EvaluationService
from api.services.experiment_service import ExperimentService
from api.services.job_service import job_manager

try:
    from app.api_client import client as api_client
except ImportError:
    from api_client import client as api_client

from app.styles import CUSTOM_CSS
from app.components.theme import (
    COLORS,
    apply_dark_theme,
    create_annotated_correlation_heatmap,
)
from app.components.cards import (
    render_page_header,
    render_section_header,
    render_metric_card,
    render_insight_banner,
    render_status_badge,
    get_status_badge_html,
    render_dataset_card,
    render_disclaimer,
    render_empty_state,
    render_error_callout,
)

logger = logging.getLogger("tabsynth.frontend")

# Page Configuration
st.set_page_config(
    page_title="TabSynth Analytics",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Inject Dark SaaS Design System CSS
st.html(CUSTOM_CSS)


# Cached CSV loader with error boundary
@st.cache_data(ttl=60)
def load_csv(path: str) -> pd.DataFrame:
    """Load CSV with caching and error handling."""
    if not os.path.exists(path):
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except (OSError, UnicodeDecodeError, pd.errors.ParserError, pd.errors.EmptyDataError):
        logger.exception("Unable to read dataset file %s", path)
        st.error("This dataset could not be opened. Check the CSV file and try uploading it again.")
        return pd.DataFrame()


METRIC_LABELS = {
    "mean_kolmogorov_smirnov": "Average numeric distribution distance",
    "mean_wasserstein_distance": "Average numeric distribution difference",
    "mean_total_variation_distance": "Average category distribution distance",
    "correlation_frobenius_distance": "Feature relationship difference",
    "c2st_accuracy": "Real-versus-synthetic classifier accuracy",
    "ks_per_feature": "Numeric distribution distance by feature",
    "ks_statistics": "Numeric distribution distance by feature",
    "tvd_per_feature": "Category distribution distance by feature",
    "tv_distances": "Category distribution distance by feature",
    "wasserstein_per_feature": "Numeric distribution difference by feature",
    "dcr_ratio": "Synthetic-to-real distance ratio",
    "mean_dcr_train": "Average distance to training records",
    "mean_dcr_test": "Average distance to held-out records",
    "dcr_5th_percentile_train": "Closest training-record distance",
    "mean_nndr": "Average nearest-record distance ratio",
    "exact_record_matches": "Exact record matches",
    "exact_match_rate": "Exact record match rate",
    "membership_inference_auroc": "Privacy inference score",
    "relative_utility_parity": "Predictive performance parity",
    "relative_f1_parity": "Predictive performance parity",
    "minority_recall_delta": "Recall change for the least common group",
    "macro_f1": "Balanced F1 score",
    "accuracy": "Accuracy",
    "minority_recall": "Recall for the least common group",
    "minority_f1": "F1 score for the least common group",
    "auroc": "Area under the ROC curve",
    "trtr": "Trained on real data",
    "tstr": "Trained on synthetic data",
    "best_val_loss": "Best training score",
    "train_loss": "Training score",
    "val_loss": "Validation score",
    "epochs_completed": "Training rounds completed",
    "final_epoch": "Training rounds completed",
}


def humanize_label(value: str) -> str:
    return METRIC_LABELS.get(value.lower(), value.replace("_", " ").replace("-", " ").title())


def status_label(value: str) -> str:
    return {
        "queued": "Queued",
        "running": "In progress",
        "completed": "Completed",
        "failed": "Needs attention",
        "cancelled": "Cancelled",
        "in_progress": "In progress",
    }.get(value.lower(), humanize_label(value))


def flatten_metrics(metrics: Dict[str, Any], prefix: str = "") -> List[Dict[str, str]]:
    rows = []
    for key, value in metrics.items():
        label = humanize_label(str(key))
        full_label = f"{prefix} — {label}" if prefix else label
        if isinstance(value, dict):
            rows.extend(flatten_metrics(value, full_label))
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            rows.append({"Metric": full_label, "Result": f"{value:.4g}"})
        elif isinstance(value, (str, bool)):
            rows.append({"Metric": full_label, "Result": str(value)})
    return rows


def csv_file_options(directory: str, records: Optional[List[Any]] = None) -> Dict[str, str]:
    options = {
        record.file_path: record.name
        for record in records or []
        if os.path.isfile(record.file_path)
    }
    for path in sorted(glob.glob(os.path.join(directory, "*.csv"))):
        options.setdefault(path, os.path.basename(path))
    return options


# Categorized 10-View Navigation Architecture
PAGE_OPTIONS = [
    # WORKSPACE
    "Overview Dashboard",
    "Dataset Manager",
    "Data Explorer",
    # GENERATION
    "Model Studio",
    "Synthetic Data Generator",
    # EVALUATION
    "Fidelity Analysis",
    "Utility Evaluation",
    "Privacy Audit",
    # RESEARCH
    "Benchmark Center",
    "Experiment Explorer",
]

PAGE_LABELS = {
    "Overview Dashboard": "Overview",
    "Dataset Manager": "Datasets",
    "Data Explorer": "Explore data",
    "Model Studio": "Train a model",
    "Synthetic Data Generator": "Generate data",
    "Fidelity Analysis": "Data similarity",
    "Utility Evaluation": "Predictive utility",
    "Privacy Audit": "Privacy checks",
    "Benchmark Center": "Compare models",
    "Experiment Explorer": "Saved results",
}

PAGE_ICONS = {
    "Overview Dashboard": "📊",
    "Dataset Manager": "📁",
    "Data Explorer": "🔍",
    "Model Studio": "⚡",
    "Synthetic Data Generator": "🧬",
    "Fidelity Analysis": "🎯",
    "Utility Evaluation": "📈",
    "Privacy Audit": "🛡️",
    "Benchmark Center": "🏆",
    "Experiment Explorer": "📜",
}

backend_online = api_client.is_online()
status_badge_html = get_status_badge_html("online" if backend_online else "offline")

# =============================================================================
# Navigation State Management & Callbacks
# =============================================================================
if "nav_page" not in st.session_state or st.session_state["nav_page"] not in PAGE_OPTIONS:
    st.session_state["nav_page"] = "Overview Dashboard"

def on_top_nav_change():
    val = st.session_state.get("top_navbar_pills")
    if val:
        st.session_state["nav_page"] = val

def on_sidebar_nav_change():
    val = st.session_state.get("sidebar_nav_radio")
    if val:
        st.session_state["nav_page"] = val

# =============================================================================
# Pinned Sticky Top Navigation Header (Always Visible While Scrolling)
# =============================================================================
with st.container(key="top_sticky_nav"):
    st.html(
        textwrap.dedent(
            f"""
            <div class="ts-top-header">
                <div class="ts-top-brand">
                    <span class="ts-top-brand-icon">🧬</span>
                    <div>
                        <div class="ts-top-brand-title">TabSynth Analytics</div>
                        <div class="ts-top-brand-subtitle">Synthetic data workspace</div>
                    </div>
                </div>
                <div class="ts-top-meta">
                    <div class="ts-top-status-badge">
                        <span class="ts-top-status-label">Service:</span>
                        {status_badge_html}
                    </div>
                </div>
            </div>
            """
        ).strip()
    )

    st.pills(
        "Navigation Views",
        PAGE_OPTIONS,
        default=st.session_state["nav_page"],
        format_func=lambda x: f"{PAGE_ICONS.get(x, '•')} {PAGE_LABELS.get(x, x)}",
        label_visibility="collapsed",
        key="top_navbar_pills",
        on_change=on_top_nav_change,
    )

page = st.session_state["nav_page"]

# Secondary Sidebar Navigation & Diagnostics (When User Expands Sidebar)
st.sidebar.html(
    textwrap.dedent(
        """
        <div class="ts-brand-box">
            <div class="ts-brand-title">🧬 TabSynth Analytics</div>
            <div class="ts-brand-subtitle">Synthetic data workspace</div>
        </div>
        """
    ).strip()
)
st.sidebar.html(
    f"""
    <div style="margin-bottom:0.75rem; padding:0.4rem 0.6rem; background:#131B2E; border:1px solid #1E283D; border-radius:6px; display:flex; align-items:center; justify-content:space-between;">
        <span style="font-size:0.75rem; color:#8F9CAE;">Service status</span>
        {status_badge_html}
    </div>
    """
)
st.sidebar.html(
    textwrap.dedent(
        "<div style='font-size:0.7rem; font-weight:700; color:#8B5CF6; letter-spacing:0.08em; margin-bottom:0.4rem; text-transform:uppercase;'>Navigation Views</div>"
    ).strip()
)
st.sidebar.radio(
    "Sidebar Navigation Views",
    PAGE_OPTIONS,
    index=PAGE_OPTIONS.index(page) if page in PAGE_OPTIONS else 0,
    format_func=lambda x: f"{PAGE_ICONS.get(x, '•')} {PAGE_LABELS.get(x, x)}",
    label_visibility="collapsed",
    key="sidebar_nav_radio",
    on_change=on_sidebar_nav_change,
)
st.sidebar.markdown("---")
st.sidebar.caption("Primary navigation is pinned in the top bar.")



# =============================================================================
# View 1: Overview Dashboard (Matching Reference Screen 1)
# =============================================================================
if page == "Overview Dashboard":
    render_page_header(
        title="Overview",
        subtitle="Manage datasets, create synthetic data, and review recent activity.",
        category="Workspace",
    )

    datasets = DatasetRepository.list_all()
    models = ModelRepository.list_all()
    jobs = JobRepository.list_all(limit=50)

    # Current workspace totals and recent job outcomes.
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_metric_card(
            title="Registered Datasets",
            value=f"{len(datasets):,}",
            icon="📁",
            subtitle="Available for training and evaluation",
        )
    with c2:
        render_metric_card(
            title="Trained Models",
            value=f"{len(models):,}",
            icon="⚡",
            subtitle="Ready for synthetic data generation",
        )
    with c3:
        completed_jobs = sum(1 for j in jobs if j.status == "completed")
        render_metric_card(
            title="Completed Jobs",
            value=f"{completed_jobs:,}",
            icon="📈",
            subtitle=f"Among the latest {len(jobs)} jobs",
        )
    with c4:
        failed_jobs = sum(1 for j in jobs if j.status == "failed")
        render_metric_card(
            title="Jobs Needing Attention",
            value=f"{failed_jobs:,}",
            icon="🛡️",
            subtitle=f"Among the latest {len(jobs)} jobs",
        )

    col_chart_left, col_chart_right = st.columns(2)

    with col_chart_left:
        render_section_header("Recent datasets", "Record counts from your latest uploads", icon="📊")
        if datasets:
            dataset_rows = [
                {"Dataset": dataset.name, "Records": dataset.num_rows}
                for dataset in datasets[:8]
            ]
            fig_datasets = px.bar(
                pd.DataFrame(dataset_rows),
                x="Dataset",
                y="Records",
                color_discrete_sequence=[COLORS["purple"]],
            )
            apply_dark_theme(fig_datasets, height=310)
            st.plotly_chart(fig_datasets, width="stretch")
        else:
            render_empty_state("No datasets yet", "Upload a dataset to see its record count here.")

    with col_chart_right:
        render_section_header("Recent job activity", "Current outcomes across your latest jobs", icon="⚡")
        if jobs:
            job_statuses = pd.Series([status_label(job.status) for job in jobs]).value_counts()
            fig_jobs = px.bar(
                x=job_statuses.index,
                y=job_statuses.values,
                labels={"x": "Status", "y": "Jobs"},
                color_discrete_sequence=[COLORS["cyan"]],
            )
            apply_dark_theme(fig_jobs, height=310)
            st.plotly_chart(fig_jobs, width="stretch")
        else:
            render_empty_state("No recent jobs", "Training and generation activity will appear here.")

    # Explain the main workflow without exposing implementation details.
    col_arc, col_job = st.columns([3, 2])

    with col_arc:
        render_section_header("Your workflow", "A simple path from source data to useful results", icon="🧬")
        with st.container(border=True):
            st.markdown(
                "1. **Upload and review** your dataset and its key characteristics.\n"
                "2. **Train a model** using the data and settings that fit your needs.\n"
                "3. **Generate and evaluate** synthetic records, then download the CSV."
            )

    with col_job:
        render_section_header("Recent activity", "Progress and outcomes for your latest jobs", icon="⚡")
        if jobs:
            job_rows = []
            for j in jobs[:6]:
                job_rows.append({
                    "Activity": humanize_label(j.job_type),
                    "Status": status_label(j.status),
                    "Progress": f"{int(j.progress * 100)}%",
                    "Updated": j.updated_at[:19] if j.updated_at else "-",
                })
            df_jobs = pd.DataFrame(job_rows)
            st.dataframe(df_jobs, width="stretch", hide_index=True)
        else:
            render_empty_state("No activity yet", "Training and generation progress will appear here.")


# =============================================================================
# View 2: Dataset Manager
# =============================================================================
elif page == "Dataset Manager":
    render_page_header(
        title="Datasets",
        subtitle="Upload datasets, review their contents, and prepare them for modeling.",
        category="Workspace",
    )

    tab_catalog, tab_upload = st.tabs(["📁 Your datasets", "📤 Upload a dataset"])

    with tab_catalog:
        registered = DatasetRepository.list_all()
        file_options = {}
        for index, record in enumerate(registered, start=1):
            label = record.name if record.name not in file_options else f"{record.name} ({index})"
            file_options[label] = (record.file_path, record.target_column, record)

        for p in sorted(glob.glob(os.path.join(settings.raw_data_dir, "*.csv"))):
            bname = os.path.basename(p)
            if not any(os.path.basename(value[0]) == bname for value in file_options.values()):
                file_options[f"Local dataset: {bname}"] = (p, None, None)

        if not file_options:
            render_empty_state(
                "No Datasets Available",
                "Upload a CSV file to review its structure and prepare it for training.",
                icon="📊",
            )
        else:
            selected_label = st.selectbox("Choose a dataset", list(file_options.keys()))
            selected_path, ds_target, ds_obj = file_options[selected_label]

            if os.path.exists(selected_path):
                df = load_csv(selected_path)
                if df.empty:
                    st.stop()
                num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
                cat_cols = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
                missing_total = int(df.isnull().sum().sum())

                render_dataset_card(
                    name=ds_obj.name if ds_obj else os.path.basename(selected_path),
                    num_rows=len(df),
                    num_cols=len(df.columns),
                    continuous_count=len(num_cols),
                    categorical_count=len(cat_cols),
                    target_col=ds_target,
                    missing_count=missing_total,
                )

                st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)
                col_m1, col_m2, col_m3, col_m4 = st.columns(4)
                with col_m1:
                    render_metric_card("Records", f"{len(df):,}", icon="🔢")
                with col_m2:
                    render_metric_card("Columns", f"{len(df.columns)}", icon="📐")
                with col_m3:
                    render_metric_card(
                        "Missing Cells",
                        f"{missing_total:,}",
                        icon="🧩",
                    )
                with col_m4:
                    dup_count = int(df.duplicated().sum())
                    render_metric_card(
                        "Duplicate Rows",
                        f"{dup_count:,}",
                        icon="📄",
                    )

                render_section_header("Dataset summary", "Columns grouped by their detected data type", icon="🏷️")
                col_f1, col_f2 = st.columns(2)
                with col_f1:
                    st.markdown(f"**Numeric features ({len(num_cols)})**")
                    if num_cols:
                        st.write(", ".join(num_cols))
                    else:
                        st.caption("No numeric columns were detected.")

                with col_f2:
                    st.markdown(f"**Category features ({len(cat_cols)})**")
                    if cat_cols:
                        st.write(", ".join(cat_cols))
                    else:
                        st.caption("No category columns were detected.")

                # Class Balance Chart
                candidate_targets = [c for c in df.columns if df[c].nunique() <= 10]
                if candidate_targets:
                    render_section_header("Outcome distribution", "Compare the share of records in each group", icon="⚖️")
                    chosen_target = st.selectbox(
                        "Outcome column",
                        candidate_targets,
                        index=candidate_targets.index(ds_target) if ds_target in candidate_targets else 0,
                    )
                    dist = df[chosen_target].value_counts(normalize=True).reset_index()
                    dist.columns = ["class", "frequency"]
                    dist["class"] = dist["class"].astype(str)

                    fig_bar = px.bar(
                        dist,
                        x="class",
                        y="frequency",
                        text=dist["frequency"].apply(lambda v: f"{v*100:.1f}%"),
                        title=f"Class Balance for '{chosen_target}'",
                    )
                    fig_bar.update_traces(marker_color=COLORS["purple"], textposition="outside")
                    apply_dark_theme(fig_bar, height=300)
                    st.plotly_chart(fig_bar, width="stretch")

                render_section_header("Record preview", "First 15 records", icon="🔍")
                st.dataframe(df.head(15), width="stretch")

                col_act1, col_act2 = st.columns([1, 4])
                with col_act1:
                    csv_data = df.to_csv(index=False).encode("utf-8")
                    st.download_button(
                        label="📥 Download CSV",
                        data=csv_data,
                        file_name=os.path.basename(selected_path),
                        mime="text/csv",
                        width="stretch",
                    )

    with tab_upload:
        render_section_header("Upload and profile a dataset", "Review its structure before training or evaluation", icon="📤")
        up_file = st.file_uploader("Choose a CSV file (up to 50 MB)", type=["csv"])
        col_up1, col_up2 = st.columns(2)
        with col_up1:
            dataset_name = st.text_input("Dataset name", value="")
        with col_up2:
            target_col = st.text_input("Outcome column (optional)", value="")

        if up_file and st.button("🚀 Upload and profile", type="primary"):
            with st.spinner("Reviewing the dataset..."):
                file_bytes = up_file.getvalue()
                try:
                    if backend_online:
                        res = api_client.upload_dataset(
                            file_bytes=file_bytes,
                            filename=up_file.name,
                            name=dataset_name or up_file.name.replace(".csv", ""),
                            target_column=target_col or None,
                        )
                        st.success(f"Uploaded {res['name']} with {res['num_rows']:,} records and {res['num_columns']} columns.")
                    else:
                        rec = DatasetService.upload_dataset(
                            file_bytes=file_bytes,
                            filename=up_file.name,
                            name=dataset_name or up_file.name.replace(".csv", ""),
                            target_column=target_col or None,
                        )
                        st.success(f"Uploaded {rec.name} with {rec.num_rows:,} records and {rec.num_columns} columns.")
                    st.rerun()
                except Exception:
                        logger.exception("Dataset upload failed")
                        render_error_callout(
                            "Upload unsuccessful",
                            "We couldn't process this dataset.",
                            hint="Check that the file is a valid CSV with column headers, then try again.",
                        )


# =============================================================================
# View 3: Data Explorer (Matching Reference Screen 4: Laptop Mockup)
# =============================================================================
elif page == "Data Explorer":
    render_page_header(
        title="Explore data",
        subtitle="Review feature distributions, relationships, and dataset quality.",
        category="Workspace",
    )

    registered = DatasetRepository.list_all()
    ds_options = {}
    for index, record in enumerate(registered, start=1):
        label = record.name if record.name not in ds_options else f"{record.name} ({index})"
        ds_options[label] = record.file_path
    for p in sorted(glob.glob(os.path.join(settings.raw_data_dir, "*.csv"))):
        bname = os.path.basename(p)
        if not any(os.path.basename(value) == bname for value in ds_options.values()):
            ds_options[f"Local dataset: {bname}"] = p

    if not ds_options:
        render_empty_state("No Datasets Found", "Please ingest a dataset in Dataset Manager before launching the explorer.")
    else:
        sel_ds_name = st.selectbox("Choose a dataset to explore", list(ds_options.keys()))
        ds_file = ds_options[sel_ds_name]

        if os.path.exists(ds_file):
            df = load_csv(ds_file)
            if df.empty:
                st.stop()
            num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
            cat_cols = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]

            # Summary cards use measurements from the selected dataset only.
            outlier_mask = pd.Series(False, index=df.index)
            for column in num_cols:
                q25 = df[column].quantile(0.25)
                q75 = df[column].quantile(0.75)
                iqr = q75 - q25
                outlier_mask |= (df[column] < q25 - 1.5 * iqr) | (df[column] > q75 + 1.5 * iqr)

            kpi_c1, kpi_c2, kpi_c3, kpi_c4 = st.columns(4)
            with kpi_c1:
                render_metric_card("Records", f"{len(df):,}", icon="🔢")
            with kpi_c2:
                render_metric_card("Columns", f"{len(df.columns)}", icon="📐", subtitle=f"{len(num_cols)} numeric · {len(cat_cols)} category")
            with kpi_c3:
                missing_cnt = int(df.isnull().sum().sum())
                render_metric_card("Missing cells", f"{missing_cnt:,}", icon="🧩")
            with kpi_c4:
                render_metric_card("Records with potential outliers", f"{int(outlier_mask.sum()):,}", icon="🔎")

            # Main visuals: feature distribution and relationships.
            col_v_left, col_v_right = st.columns([1, 1])

            with col_v_left:
                feature_choice = st.selectbox("Choose a feature to inspect", list(df.columns))
                if feature_choice in num_cols:
                    mean_val = df[feature_choice].mean()
                    med_val = df[feature_choice].median()
                    q25_val = df[feature_choice].quantile(0.25)
                    q75_val = df[feature_choice].quantile(0.75)
                    q95_val = df[feature_choice].quantile(0.95)

                    fig_hist = px.histogram(
                        df,
                        x=feature_choice,
                        nbins=35,
                        title=f"Distribution of {feature_choice}",
                        color_discrete_sequence=["#8B5CF6"],
                    )
                    apply_dark_theme(fig_hist, height=320)
                    st.plotly_chart(fig_hist, width="stretch")

                    # Summary values below the distribution.
                    q_c1, q_c2, q_c3, q_c4, q_c5 = st.columns(5)
                    q_c1.caption(f"Average: **{mean_val:.2f}**")
                    q_c2.caption(f"Median: **{med_val:.2f}**")
                    q_c3.caption(f"25th percentile: **{q25_val:.2f}**")
                    q_c4.caption(f"75th percentile: **{q75_val:.2f}**")
                    q_c5.caption(f"95th percentile: **{q95_val:.2f}**")
                else:
                    category_counts = (
                        df[feature_choice].astype(str).value_counts().head(20)
                        .rename_axis("Category").reset_index(name="Records")
                    )
                    fig_categories = px.bar(
                        category_counts,
                        x="Category",
                        y="Records",
                        title=f"Values in {feature_choice}",
                        color_discrete_sequence=[COLORS["purple"]],
                    )
                    apply_dark_theme(fig_categories, height=320)
                    st.plotly_chart(
                        fig_categories,
                        width="stretch",
                    )

            with col_v_right:
                if len(num_cols) >= 2:
                    corr_mat = df[num_cols[:6]].corr()
                    fig_corr = create_annotated_correlation_heatmap(corr_mat, title="Relationships between numeric features", height=350)
                    st.plotly_chart(fig_corr, width="stretch")
                else:
                    st.info("Add at least two numeric columns to compare relationships between features.")

            # Describe the observed relationship without inferring model behavior.
            if len(num_cols) >= 2:
                top_pair = corr_mat.abs().unstack().sort_values(ascending=False)
                top_pair = top_pair[top_pair < 1.0]
                if len(top_pair) > 0:
                    c1_name, c2_name = top_pair.index[0]
                    r_val = corr_mat.loc[c1_name, c2_name]
                    render_insight_banner(
                        message=f"The strongest numeric relationship is between '{c1_name}' and '{c2_name}' (correlation {r_val:.2f}). Correlation describes association, not cause and effect.",
                        highlight_text="Dataset insight",
                    )


# =============================================================================
# View 4: Model Studio
# =============================================================================
elif page == "Model Studio":
    render_page_header(
        title="Train a model",
        subtitle="Choose a dataset and train a model for generating synthetic records.",
        category="Generation",
    )

    datasets = DatasetRepository.list_all()
    ds_choices = {d.name: d for d in datasets}
    if not ds_choices:
        for p in sorted(glob.glob(os.path.join(settings.raw_data_dir, "*.csv"))):
            ds_choices[f"Local dataset: {os.path.basename(p)}"] = p

    if not ds_choices:
        render_empty_state("No datasets available", "Upload a dataset before training a model.")
    else:
        render_section_header("Training settings", "Select the data and outcome you want the model to learn", icon="⚙️")
        col_m1, col_m2 = st.columns(2)

        with col_m1:
            sel_ds_key = st.selectbox("Training dataset", list(ds_choices.keys()))
            chosen_obj = ds_choices[sel_ds_key]
            if isinstance(chosen_obj, str):
                dpath = chosen_obj
                ds_id = None
                df_temp = load_csv(dpath)
                if df_temp.empty:
                    st.stop()
                candidate_targets = [c for c in df_temp.columns if df_temp[c].nunique() <= 10]
            else:
                dpath = chosen_obj.file_path
                ds_id = chosen_obj.id
                df_temp = load_csv(dpath)
                if df_temp.empty:
                    st.stop()
                candidate_targets = [c for c in df_temp.columns if df_temp[c].nunique() <= 10]
                if chosen_obj.target_column and chosen_obj.target_column not in candidate_targets:
                    candidate_targets.insert(0, chosen_obj.target_column)

            target_choices = [None, *candidate_targets]
            target_col = st.selectbox(
                "Outcome column",
                target_choices,
                format_func=lambda value: value or "No outcome column",
                help="Choose a column to guide generation, or leave it unset for unconditional generation.",
            )

            model_type = st.radio(
                "Model",
                ["hybrid_transformer_mlp", "mlp_baseline"],
                format_func=lambda value: (
                    "TabSynth model (recommended)"
                    if value == "hybrid_transformer_mlp"
                    else "Lightweight baseline"
                ),
            )
            model_name = st.text_input("Model name", value="TabSynth model")

        with col_m2:
            with st.expander("Advanced settings (optional)"):
                epochs = st.slider("Training rounds", min_value=1, max_value=100, value=20, step=1)
                steps = st.slider("Generation detail", min_value=10, max_value=200, value=50, step=10)
                batch_size = st.select_slider("Records processed together", options=[64, 128, 256, 512], value=256)
                lr = st.select_slider("Learning rate", options=[1e-4, 2e-4, 5e-4, 1e-3], value=2e-4)
                schedule = st.selectbox(
                    "Noise schedule",
                    ["cosine", "linear"],
                    format_func=lambda value: "Smooth (recommended)" if value == "cosine" else "Linear",
                )
                random_seed = st.number_input(
                    "Repeatability seed",
                    min_value=0,
                    max_value=999999,
                    value=42,
                    help="Use the same value to make training runs more repeatable.",
                )
                device_options = {
                    "Automatic (recommended)": "auto",
                    "Apple chip": "mps",
                    "NVIDIA GPU": "cuda",
                    "CPU": "cpu",
                }
                device_label = st.selectbox("Processing device", list(device_options.keys()))
                dev_choice = device_options[device_label]

        if st.button("🚀 Start training", type="primary"):
            with st.spinner("Starting model training..."):
                train_payload = {
                    "data_path": dpath,
                    "dataset_id": ds_id,
                    "model_name": model_name.strip() or "TabSynth model",
                    "target_column": target_col,
                    "model_type": model_type,
                    "hyperparameters": {
                        "epochs": epochs,
                        "diffusion_steps": steps,
                        "batch_size": batch_size,
                        "learning_rate": lr,
                        "noise_schedule": schedule,
                        "seed": random_seed,
                    },
                    "device": dev_choice,
                }
                try:
                    if backend_online:
                        api_client.start_training(train_payload)
                    else:
                        from api.schemas.models import TrainRequest, TrainHyperparameters
                        req = TrainRequest(
                            data_path=dpath,
                            dataset_id=ds_id,
                            model_name=model_name,
                            target_column=target_col,
                            model_type=model_type,
                            hyperparameters=TrainHyperparameters(
                                epochs=epochs,
                                diffusion_steps=steps,
                                batch_size=batch_size,
                                learning_rate=lr,
                                noise_schedule=schedule,
                                seed=random_seed,
                            ),
                            device=dev_choice,
                        )
                        ModelService.start_training_job(req)
                    st.success("Training started. Follow its progress below.")
                except Exception:
                    logger.exception("Model training could not be started")
                    render_error_callout(
                        "Training could not be started",
                        "We couldn't start a training run with these settings.",
                        hint="Check the dataset and selected outcome column, then try again.",
                    )

    render_section_header("Training progress", "Follow recent training runs and cancel one that is still in progress", icon="📋")
    training_jobs = [j for j in JobRepository.list_all(limit=20) if j.job_type == "training"]
    if training_jobs:
        for j in training_jobs[:5]:
            status_html = get_status_badge_html(j.status, pulse=(j.status == "running"))
            with st.expander(f"Training run • {status_label(j.status)} ({int(j.progress * 100)}%)", expanded=(j.status == "running")):
                st.html(status_html)
                st.progress(j.progress)
                if j.total_steps:
                    st.caption(f"Training round {j.current_step} of {j.total_steps}")
                if isinstance(j.result, dict):
                    result_columns = st.columns(2)
                    if j.result.get("best_val_loss") is not None:
                        with result_columns[0]:
                            render_metric_card("Best training score", f"{j.result['best_val_loss']:.4f}")
                    if j.result.get("epochs_completed") is not None:
                        with result_columns[1]:
                            render_metric_card("Rounds completed", f"{j.result['epochs_completed']}")
                if j.error:
                    logger.warning("Training job %s finished with an error", j.id)
                    render_error_callout(
                        "Training was not completed",
                        "The model could not be trained with this run.",
                        hint="Try fewer training rounds or review the selected dataset.",
                    )
                if j.status in ["queued", "running"]:
                    if st.button("Cancel training", key=f"btn_cancel_{j.id}"):
                        job_manager.cancel_job(j.id)
                        st.info("Training cancellation requested.")
                        st.rerun()
    else:
        render_empty_state("No training runs yet", "Choose a dataset and start training to see progress here.")


# =============================================================================
# View 5: Synthetic Data Generator
# =============================================================================
elif page == "Synthetic Data Generator":
    render_page_header(
        title="Generate data",
        subtitle="Create synthetic records from a trained model, with optional outcome guidance.",
        category="Generation",
    )

    models = ModelRepository.list_all()
    model_choices = {}
    for index, model in enumerate(models, start=1):
        label = model.name if model.name not in model_choices else f"{model.name} ({index})"
        model_choices[label] = model.checkpoint_path

    checkpoint_paths = sorted(
        glob.glob(os.path.join(settings.checkpoint_dir, "*", "*.pt"))
        + glob.glob(os.path.join(settings.checkpoint_dir, "*.pt"))
    )
    for index, ckpt_path in enumerate(checkpoint_paths, start=1):
        if ckpt_path not in model_choices.values():
            model_choices[f"Saved model {index}"] = ckpt_path

    if not model_choices:
        render_empty_state("No trained models yet", "Train a model before generating synthetic records.")
    else:
        render_section_header("Generation settings", "Choose a trained model and how many records to create", icon="🎛️")
        col_g1, col_g2 = st.columns(2)

        with col_g1:
            sel_model_label = st.selectbox("Choose a trained model", list(model_choices.keys()))
            selected_ckpt = model_choices[sel_model_label]
            num_samples = st.slider("Number of records", min_value=100, max_value=5000, value=500, step=100)
            condition_mode = st.selectbox(
                "Outcome distribution",
                ["balanced", "natural", "class_specific", "unconditional"],
                format_func=lambda x: {
                    "balanced": "Balanced groups",
                    "natural": "Match the training data",
                    "class_specific": "Choose one group",
                    "unconditional": "No outcome guidance",
                }.get(x, x),
            )

        with col_g2:
            specific_cls = None
            if condition_mode == "class_specific":
                specific_cls = st.number_input("Group number", min_value=0, max_value=10, value=1)
            with st.expander("Advanced settings (optional)"):
                cfg_scale = st.slider(
                    "Outcome guidance strength",
                    min_value=0.0,
                    max_value=3.0,
                    value=1.25,
                    step=0.25,
                    help="Higher values more strongly favor the selected outcome group.",
                )
                steps = st.slider("Generation detail", min_value=10, max_value=200, value=50, step=10)
            output_name = st.text_input(
                "Output file name",
                value="generated_samples.csv",
                help="The generated CSV will be saved in your synthetic datasets.",
            )

        if st.button("🚀 Generate records", type="primary"):
            with st.spinner("Creating synthetic records..."):
                gen_payload = {
                    "checkpoint_path": selected_ckpt,
                    "num_samples": num_samples,
                    "condition_strategy": condition_mode,
                    "specific_class": specific_cls,
                    "cfg_scale": cfg_scale,
                    "steps": steps,
                    "output_path": os.path.join(
                        settings.synthetic_data_dir,
                        os.path.basename(output_name.strip() or "generated_samples.csv"),
                    ),
                }
                try:
                    start_t = time.time()
                    if backend_online:
                        res = api_client.generate(gen_payload)
                        out_path = res["output_path"]
                        sample_cnt = res['num_samples']
                    else:
                        from api.schemas.generation import GenerateRequest
                        req = GenerateRequest(**gen_payload)
                        res = GenerationService.generate(req)
                        out_path = res.output_path
                        sample_cnt = res.num_samples
                    duration = time.time() - start_t

                    st.success(f"Created {sample_cnt:,} synthetic records in {duration:.2f} seconds.")

                    if os.path.exists(out_path):
                        synth_df = pd.read_csv(out_path)
                        render_section_header("Generated data preview", "First 15 records", icon="👁️")
                        st.dataframe(synth_df.head(15), width="stretch")

                        csv_data = synth_df.to_csv(index=False).encode("utf-8")
                        st.download_button(
                            label="📥 Download synthetic CSV",
                            data=csv_data,
                            file_name=os.path.basename(out_path),
                            mime="text/csv",
                            width="stretch",
                        )
                    else:
                        st.info("The records were created, but their preview is not available in this workspace.")
                except Exception:
                    logger.exception("Synthetic data generation failed")
                    render_error_callout(
                        "Generation unsuccessful",
                        "We couldn't create synthetic records with this model and these settings.",
                        hint="Choose a trained model and try again with fewer records or simpler settings.",
                    )


# =============================================================================
# View 6: Fidelity Analysis
# =============================================================================
elif page == "Fidelity Analysis":
    render_page_header(
        title="Data similarity",
        subtitle="Compare numeric patterns, category proportions, and relationships in real and generated data.",
        category="Evaluation",
    )

    real_options = csv_file_options(settings.raw_data_dir, DatasetRepository.list_all())
    synth_options = csv_file_options(settings.synthetic_data_dir)

    if not real_options or not synth_options:
        render_empty_state("More data needed", "Choose a real dataset and generate synthetic records before comparing fidelity.")
    else:
        col_f1, col_f2 = st.columns(2)
        with col_f1:
            sel_real = st.selectbox(
                "Real dataset",
                list(real_options),
                format_func=lambda path: real_options[path],
            )
        with col_f2:
            sel_synth = st.selectbox(
                "Synthetic dataset",
                list(synth_options),
                format_func=lambda path: synth_options[path],
            )

        if st.button("🚀 Compare datasets", type="primary"):
            with st.spinner("Comparing the selected datasets..."):
                try:
                    if backend_online:
                        results = api_client.evaluate_fidelity(sel_real, sel_synth)
                    else:
                        results = EvaluationService.evaluate_fidelity(sel_real, sel_synth)

                    render_section_header("Similarity summary", "Smaller differences indicate closer statistical patterns", icon="🎯")
                    m1, m2, m3, m4 = st.columns(4)
                    with m1:
                        render_metric_card(
                            "Numeric pattern difference",
                            f"{results['mean_kolmogorov_smirnov']:.4f}",
                            delta_positive=(results['mean_kolmogorov_smirnov'] < 0.15),
                            icon="📉",
                            subtitle="Average distance between numeric distributions",
                        )
                    with m2:
                        render_metric_card(
                            "Category proportion difference",
                            f"{results['mean_total_variation_distance']:.4f}",
                            delta_positive=(results['mean_total_variation_distance'] < 0.25),
                            icon="📊",
                            subtitle="Average distance between category proportions",
                        )
                    with m3:
                        render_metric_card(
                            "Feature relationship difference",
                            f"{results['correlation_frobenius_distance']:.4f}",
                            delta_positive=(results['correlation_frobenius_distance'] < 2.0),
                            icon="📐",
                            subtitle="Difference in relationships between features",
                        )
                    with m4:
                        c2st = results.get("c2st_accuracy")
                        render_metric_card(
                            "Real-versus-synthetic check",
                            f"{c2st:.4f}" if isinstance(c2st, (int, float)) else "—",
                            delta_positive=(abs(c2st - 0.5) < 0.15) if isinstance(c2st, (int, float)) else True,
                            icon="🤖",
                            subtitle="Values near 0.50 mean the groups are harder to distinguish",
                        )

                    # Compare actual feature distributions from the selected files.
                    render_section_header("Feature comparison", "Compare a feature across both datasets", icon="📈")
                    df_r = load_csv(sel_real)
                    df_s = load_csv(sel_synth)
                    common_cols = [c for c in df_r.columns if c in df_s.columns]

                    if common_cols:
                        col_to_plot = st.selectbox("Feature to inspect marginal overlay", common_cols)
                        if pd.api.types.is_numeric_dtype(df_r[col_to_plot]):
                            fig_overlay = go.Figure()
                            fig_overlay.add_trace(go.Histogram(
                                x=df_r[col_to_plot],
                                name="Real data",
                                opacity=0.6,
                                histnorm="probability density",
                                marker_color=COLORS["cyan"],
                            ))
                            fig_overlay.add_trace(go.Histogram(
                                x=df_s[col_to_plot],
                                name="Synthetic data",
                                opacity=0.6,
                                histnorm="probability density",
                                marker_color=COLORS["purple"],
                            ))
                            fig_overlay.update_layout(barmode="overlay")
                            apply_dark_theme(fig_overlay, title=f"Numeric values: {col_to_plot}", height=350)
                            st.plotly_chart(fig_overlay, width="stretch")
                        else:
                            pr = df_r[col_to_plot].value_counts(normalize=True).reset_index()
                            pr.columns = ["category", "real"]
                            ps = df_s[col_to_plot].value_counts(normalize=True).reset_index()
                            ps.columns = ["category", "synthetic"]
                            merged = pd.merge(pr, ps, on="category", how="outer").fillna(0.0)
                            merged["category"] = merged["category"].astype(str)

                            fig_cat_overlay = px.bar(
                                merged,
                                x="category",
                                y=["real", "synthetic"],
                                barmode="group",
                                color_discrete_sequence=[COLORS["cyan"], COLORS["purple"]],
                                title=f"Category proportions: {col_to_plot}",
                            )
                            apply_dark_theme(fig_cat_overlay, height=350)
                            st.plotly_chart(fig_cat_overlay, width="stretch")

                    render_section_header("Feature-level comparison", icon="📋")
                    col_ks = results.get("ks_per_feature", results.get("per_column_ks", {}))
                    col_tvd = results.get("tvd_per_feature", results.get("per_column_tvd", {}))
                    metric_rows = []
                    for col_name, ks_val in col_ks.items():
                        metric_rows.append({
                            "Feature": col_name,
                            "Type": "Numeric",
                            "Measure": "Distribution difference",
                            "Distance": f"{ks_val:.4f}",
                            "Reading": "Close" if ks_val < 0.1 else ("Some difference" if ks_val < 0.25 else "Large difference"),
                        })
                    for col_name, tvd_val in col_tvd.items():
                        metric_rows.append({
                            "Feature": col_name,
                            "Type": "Category",
                            "Measure": "Proportion difference",
                            "Distance": f"{tvd_val:.4f}",
                            "Reading": "Close" if tvd_val < 0.15 else ("Some difference" if tvd_val < 0.3 else "Large difference"),
                        })
                    if metric_rows:
                        st.dataframe(pd.DataFrame(metric_rows), width="stretch", hide_index=True)

                except Exception:
                    logger.exception("Fidelity comparison failed")
                    render_error_callout(
                        "Comparison unsuccessful",
                        "We couldn't compare these datasets.",
                        hint="Choose datasets with compatible columns and try again.",
                    )


# =============================================================================
# View 7: Utility Evaluation
# =============================================================================
elif page == "Utility Evaluation":
    render_page_header(
        title="Predictive utility",
        subtitle="Check whether models trained on synthetic data perform similarly on real data.",
        category="Evaluation",
    )

    st.info(
        "This comparison trains the same type of predictive model on real and synthetic records, "
        "then measures both on real records."
    )
    real_options = csv_file_options(settings.raw_data_dir, DatasetRepository.list_all())
    synth_options = csv_file_options(settings.synthetic_data_dir)

    if real_options and synth_options:
        col_u1, col_u2, col_u3 = st.columns(3)
        with col_u1:
            u_real = st.selectbox(
                "Real dataset",
                list(real_options),
                format_func=lambda path: real_options[path],
                key="u_real",
            )
        with col_u2:
            u_synth = st.selectbox(
                "Synthetic dataset",
                list(synth_options),
                format_func=lambda path: synth_options[path],
                key="u_synth",
            )
        with col_u3:
            df_temp = load_csv(u_real)
            cand_targets = [c for c in df_temp.columns if df_temp[c].nunique() <= 10]
            if not cand_targets:
                st.info("This dataset has no suitable outcome column for predictive evaluation.")
                st.stop()
            u_target = st.selectbox("Outcome column", cand_targets)

        if st.button("🚀 Compare predictive performance", type="primary"):
            with st.spinner("Comparing predictive performance..."):
                try:
                    if backend_online:
                        results = api_client.evaluate_utility(u_real, u_synth, u_real, u_target)
                    else:
                        results = EvaluationService.evaluate_utility(u_real, u_synth, u_real, u_target)

                    render_section_header("Predictive performance", icon="📈")
                    for clf, metrics in results.items():
                        st.markdown(f"#### {humanize_label(clf)}")
                        c1, c2, c3, c4 = st.columns(4)
                        with c1:
                            render_metric_card("Real-data F1 score", f"{metrics['trtr']['macro_f1']:.4f}", icon="🎯")
                        with c2:
                            render_metric_card("Synthetic-data F1 score", f"{metrics['tstr']['macro_f1']:.4f}", icon="⚡")
                        with c3:
                            parity = metrics['relative_utility_parity']
                            render_metric_card(
                                "Performance parity",
                                f"{parity:.4f}",
                                icon="⚖️",
                                subtitle="1.0 means matching performance",
                            )
                        with c4:
                            m_delta = metrics['minority_recall_delta']
                            render_metric_card(
                                "Least common group recall change",
                                f"{m_delta:+.4f}",
                                icon="🛡️",
                            )
                        st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)

                    render_section_header("Real and synthetic data comparison", icon="📊")
                    chart_rows = []
                    for clf, metrics in results.items():
                        chart_rows.append({"Predictive model": humanize_label(clf), "Training data": "Real data", "F1 score": metrics['trtr']['macro_f1']})
                        chart_rows.append({"Predictive model": humanize_label(clf), "Training data": "Synthetic data", "F1 score": metrics['tstr']['macro_f1']})
                    fig_comp = px.bar(
                        pd.DataFrame(chart_rows),
                        x="Predictive model",
                        y="F1 score",
                        color="Training data",
                        barmode="group",
                        color_discrete_sequence=[COLORS["cyan"], COLORS["purple"]],
                        title="Predictive performance on real records",
                    )
                    apply_dark_theme(fig_comp, height=340)
                    st.plotly_chart(fig_comp, width="stretch")

                except Exception:
                    logger.exception("Predictive performance comparison failed")
                    render_error_callout(
                        "Comparison unsuccessful",
                        "We couldn't compare predictive performance.",
                        hint="Confirm the outcome column exists in both datasets and try again.",
                    )
    else:
        render_empty_state(
            "More data needed",
            "Upload a real dataset and generate synthetic records before comparing predictive performance.",
        )


# =============================================================================
# View 8: Privacy Audit
# =============================================================================
elif page == "Privacy Audit":
    render_page_header(
        title="Privacy checks",
        subtitle="Review checks for copied records and similarity to the training data.",
        category="Evaluation",
    )

    render_disclaimer(
        title="Important note",
        message=(
            "These checks estimate risk on the records tested. They do not guarantee anonymity or provide "
            "formal differential privacy protection, and should not be treated as a compliance certification."
        ),
    )

    real_options = csv_file_options(settings.raw_data_dir, DatasetRepository.list_all())
    synth_options = csv_file_options(settings.synthetic_data_dir)

    if real_options and synth_options:
        col_p1, col_p2 = st.columns(2)
        with col_p1:
            p_real = st.selectbox(
                "Real dataset",
                list(real_options),
                format_func=lambda path: real_options[path],
                key="p_real",
            )
        with col_p2:
            p_synth = st.selectbox(
                "Synthetic dataset",
                list(synth_options),
                format_func=lambda path: synth_options[path],
                key="p_synth",
            )

        subsample = st.slider("Records to include in the check", min_value=100, max_value=1000, value=300, step=100)

        if st.button("🚀 Check privacy risk", type="primary"):
            with st.spinner("Checking for record similarity..."):
                try:
                    if backend_online:
                        res = api_client.evaluate_privacy(p_real, p_real, p_synth, subsample=subsample)
                    else:
                        res = EvaluationService.evaluate_privacy(p_real, p_real, p_synth, subsample_size=subsample)

                    render_section_header("Privacy check results", icon="🛡️")
                    c1, c2, c3 = st.columns(3)
                    with c1:
                        render_metric_card(
                            "Relative record distance",
                            f"{res['dcr_ratio']:.4f}" if res.get("dcr_ratio") is not None else "—",
                            icon="📏",
                            subtitle="A value near 1 means similar distances to training and held-out records",
                        )
                    with c2:
                        render_metric_card(
                            "Exact record matches",
                            f"{res['exact_record_matches']}" if res.get("exact_record_matches") is not None else "—",
                            icon="🔒",
                            subtitle="Records identical to a training record",
                        )
                    with c3:
                        mia = res.get("membership_inference_auroc")
                        render_metric_card(
                            "Privacy inference check",
                            f"{mia:.4f}" if isinstance(mia, (int, float)) else "—",
                            icon="🕵️",
                            subtitle="Values near 0.50 indicate limited ability to distinguish membership",
                        )

                    risk = res.get("privacy_risk_assessment")
                    st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)
                    if risk:
                        render_status_badge(risk, pulse=False)

                    render_section_header("Additional privacy measures", icon="📋")
                    p_details = [
                        {"Measure": "Average distance to training records", "Result": f"{res['mean_dcr_train']:.4f}" if res.get("mean_dcr_train") is not None else "—"},
                        {"Measure": "Average distance to held-out records", "Result": f"{res['mean_dcr_test']:.4f}" if res.get("mean_dcr_test") is not None else "—"},
                        {"Measure": "Closest training-record distance", "Result": f"{res['dcr_5th_percentile_train']:.4f}" if res.get("dcr_5th_percentile_train") is not None else "—"},
                        {"Measure": "Nearest-record distance ratio", "Result": f"{res['mean_nndr']:.4f}" if res.get("mean_nndr") is not None else "—"},
                    ]
                    st.dataframe(pd.DataFrame(p_details), width="stretch", hide_index=True)

                except Exception:
                    logger.exception("Privacy check failed")
                    render_error_callout(
                        "Privacy check unsuccessful",
                        "We couldn't complete the privacy checks.",
                        hint="Choose compatible datasets or reduce the number of records included.",
                    )
    else:
        render_empty_state(
            "More data needed",
            "Upload a real dataset and generate synthetic records before checking privacy risk.",
        )


# =============================================================================
# View 9: Benchmark Center
# =============================================================================
elif page == "Benchmark Center":
    render_page_header(
        title="Compare models",
        subtitle="Compare models using recorded dataset quality, predictive performance, and privacy measures.",
        category="Research",
    )

    benchmark_path = os.path.join(settings.experiment_dir, "benchmark_summary.csv")
    benchmark_df = load_csv(benchmark_path)
    if benchmark_df.empty:
        render_empty_state(
            "No benchmark results available",
            "Recorded model comparisons will appear here when benchmark results are available.",
        )
    else:
        model_names = {
            "Gaussian_Copula": "Statistical baseline",
            "TVAE": "Variational baseline",
            "TabDDPM_MLP": "Diffusion baseline",
            "TabSynth_Hybrid": "TabSynth AI",
        }
        benchmark_df["Model"] = benchmark_df["Model"].map(model_names).fillna(
            benchmark_df["Model"].map(lambda value: humanize_label(str(value)))
        )
        benchmark_df["Privacy Risk"] = benchmark_df["Privacy Risk"].map(
            lambda value: status_label(str(value))
        )
        columns = {
            "Model": "Model",
            "Throughput (rows/s)": "Records generated per second",
            "Mean KS ↓": "Numeric pattern difference",
            "Mean Wasserstein ↓": "Numeric distribution difference",
            "Mean TVD ↓": "Category proportion difference",
            "Correlation Frob. ↓": "Feature relationship difference",
            "C2ST ROC-AUC (~0.5)": "Real-versus-synthetic distinction score",
            "TSTR RF Macro-F1 ↑": "Predictive F1 score",
            "TSTR/TRTR F1 Parity ↑": "Predictive performance parity",
            "Mean DCR Train": "Average distance to training records",
            "DCR Ratio (~1.0)": "Relative record distance",
            "NNDR Mean": "Nearest-record distance ratio",
            "Exact Matches": "Exact record matches",
            "MIA ROC-AUC (~0.5)": "Privacy inference score",
            "Privacy Risk": "Privacy check",
        }
        visible_columns = [column for column in columns if column in benchmark_df.columns]
        comparison = benchmark_df[visible_columns].rename(columns=columns)

        render_section_header("Recorded benchmark results", "Values shown are from the saved benchmark comparison", icon="🏆")
        st.dataframe(comparison, width="stretch", hide_index=True)

        parity_column = "TSTR/TRTR F1 Parity ↑"
        if parity_column in benchmark_df.columns:
            chart_data = benchmark_df[["Model", parity_column]].rename(
                columns={parity_column: "Predictive performance parity"}
            )
            fig_parity = px.bar(
                chart_data,
                x="Model",
                y="Predictive performance parity",
                color_discrete_sequence=[COLORS["purple"]],
                title="Predictive performance parity by model",
            )
            apply_dark_theme(fig_parity, height=340)
            st.plotly_chart(
                fig_parity,
                width="stretch",
            )


# =============================================================================
# View 10: Experiment Explorer
# =============================================================================
elif page == "Experiment Explorer":
    render_page_header(
        title="Saved results",
        subtitle="Review saved evaluation results and export their metric summaries.",
        category="Research",
    )

    try:
        exps = ExperimentService.list_experiments()
    except Exception:
        logger.exception("Saved evaluation results could not be loaded")
        exps = [e.model_dump() for e in ExperimentRepository.list_all()]

    if not exps:
        render_empty_state("No saved results yet", "Run a fidelity, predictive performance, or privacy check to save results here.")
    else:
        render_section_header("Saved evaluation results", "Search by name and choose a result to inspect", icon="📜")
        col_c1, col_c2 = st.columns([2, 1])
        with col_c1:
            search_query = st.text_input("Search results by name", value="")
        with col_c2:
            sort_order = st.selectbox("Sort order", ["Newest first", "Oldest first"])

        filtered_exps = exps
        if search_query:
            filtered_exps = [
                experiment
                for experiment in filtered_exps
                if search_query.lower() in experiment.get("name", "").lower()
            ]
        filtered_exps = sorted(
            filtered_exps,
            key=lambda experiment: experiment.get("created_at") or "",
            reverse=(sort_order == "Newest first"),
        )

        if filtered_exps:
            exp_labels = {}
            for index, experiment in enumerate(filtered_exps, start=1):
                name = experiment.get("name") or f"Saved result {index}"
                label = name if name not in exp_labels else f"{name} ({index})"
                exp_labels[label] = experiment["id"]
            sel_exp_label = st.selectbox("Choose a saved result", list(exp_labels))
            sel_id = exp_labels[sel_exp_label]

            try:
                details = ExperimentService.get_experiment(sel_id)
            except Exception:
                logger.exception("Saved result details could not be loaded")
                render_error_callout(
                    "Result unavailable",
                    "We couldn't load this saved result.",
                    hint="Refresh the page or choose another result.",
                )
                details = None

            if details:
                metrics_data = details.get("metrics", {})
                st.markdown(f"### {details.get('name') or sel_exp_label}")
                if details.get("created_at"):
                    st.caption(f"Saved {details['created_at'][:19].replace('T', ' ')}")

                metric_rows = flatten_metrics(metrics_data) if isinstance(metrics_data, dict) else []
                if metric_rows:
                    st.dataframe(
                        pd.DataFrame(metric_rows),
                        width="stretch",
                        hide_index=True,
                    )

                    for metric_key, chart_title in (
                        ("ks_per_feature", "Numeric distribution difference by feature"),
                        ("tvd_per_feature", "Category proportion difference by feature"),
                    ):
                        feature_metrics = metrics_data.get(metric_key)
                        if isinstance(feature_metrics, dict) and feature_metrics:
                            feature_df = pd.DataFrame(
                                [
                                    {"Feature": feature, "Difference": value}
                                    for feature, value in feature_metrics.items()
                                    if isinstance(value, (int, float))
                                ]
                            )
                            if not feature_df.empty:
                                fig_metrics = px.bar(
                                    feature_df,
                                    x="Feature",
                                    y="Difference",
                                    title=chart_title,
                                    color_discrete_sequence=[COLORS["cyan"]],
                                )
                                apply_dark_theme(fig_metrics, height=320)
                                st.plotly_chart(
                                    fig_metrics,
                                    width="stretch",
                                )
                else:
                    st.info("This saved result does not contain a readable metric summary.")

                flat_df = pd.DataFrame(metric_rows, columns=["Metric", "Result"])
                csv_bytes = flat_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="📥 Download metrics CSV",
                    data=csv_bytes,
                    file_name=f"{os.path.basename(details.get('name') or 'saved_result').replace(' ', '_')}_metrics.csv",
                    mime="text/csv",
                    width="stretch",
                )
        else:
            render_empty_state("No matching results", "Try a different search term.")
