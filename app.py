import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from io import StringIO
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

st.set_page_config(page_title="Cloud Economics – Week 10 Activity", layout="wide")

# small helper to ensure the top of the app has enough padding so the title is not visually cut
def adjust_top_padding(padding: str = "2.5rem"):
    """
    Inject CSS to add top padding to Streamlit's block container.
    Tweak padding value if title still appears clipped (e.g. "3rem", "40px").
    """
    st.markdown(
        f"""
        <style>
        /* main content container padding to avoid top overlap / clipped title */
        .block-container {{ padding-top: {padding} !important; }}
        /* ensure header area uses full height (fallback for older streamlit versions) */
        header {{ padding-top: 0.5rem; }}
        </style>
        """,
        unsafe_allow_html=True,
    )

# call immediately so layout is adjusted on load
adjust_top_padding("2.5rem")


def safe_styler(df: pd.DataFrame, fmt_map: dict):
    # If no data, just return an empty styler
    if df is None or df.empty:
        return df.style

    df = df.copy()
    df = df.loc[:, ~df.columns.duplicated()]

    # If fmt_map is not a proper dict, skip formatting
    if not isinstance(fmt_map, dict):
        return df.style

    allowed: dict[str, str] = {}

    for col, fmt in fmt_map.items():
        if col not in df.columns:
            continue

        series = df[col]

        # Only deal with 1-D data (Series-like)
        if getattr(series, "ndim", 1) != 1:
            continue

        try:
            coerced = pd.to_numeric(series, errors="coerce")
        except TypeError:
            # weird dtype -> skip
            continue

        if coerced.notna().any() or pd.api.types.is_numeric_dtype(series):
            allowed[col] = fmt

    return df.style.format(allowed)

st.title("☁️ Cloud Economics – Week 10 Activity")

st.markdown("""
Done by: Danylo Chystov
- Student ID: 991560947
""")

df = st.session_state.get("df")
no_file_msg = "No CSV uploaded. Use the sidebar to upload a CSV."

ts1, ts2, ts3, ts4, ts5, conclusion = st.tabs([
    "📄 Data Exploration",
    "📊 Cost Visibility",
    "🗄️ Tagging Compliance",
    "🤖 Visualization Dashboard",
    "📈 Tag Rec. Workflow",
    "🏁 Conclusion"
])

# new helper: return three DataFrames (tagged, untagged, missing)
def get_tagged_subsets(df: pd.DataFrame, tag_col: str = "Tagged",
                       tagged_values=None, untagged_values=None):
    
    if tagged_values is None:
        tagged_values = {"yes", "true", "1", "tagged", "y"}
    if untagged_values is None:
        untagged_values = {"no", "false", "0", "untagged", "n"}

    if tag_col not in df.columns:
        # return empty DataFrames with same columns
        empty = pd.DataFrame(columns=df.columns)
        return empty.copy(), empty.copy(), empty.copy()

    # identify missing (NaN or empty after strip)
    col_series = df[tag_col].astype(object)
    is_missing = col_series.isnull() | (col_series.astype(str).str.strip() == "")
    df_missing = df[is_missing].copy()

    remaining = df[~is_missing].copy()
    lowered = remaining[tag_col].astype(str).str.strip().str.lower()

    is_tagged = lowered.isin(tagged_values)
    is_untagged = lowered.isin(untagged_values)

    df_tagged = remaining[is_tagged].copy()
    df_untagged = remaining[is_untagged].copy()

    return df_tagged, df_untagged, df_missing

# new helper to update and persist subsets
def update_tagged_subsets(df_in: pd.DataFrame, tag_col: str = "Tagged"):
    """
    Compute tagged/untagged/missing subsets and store them in st.session_state.
    Returns (df_tagged, df_untagged, df_missing).
    """
    df_tagged, df_untagged, df_missing = get_tagged_subsets(df_in, tag_col=tag_col)
    st.session_state["df_tagged"] = df_tagged
    st.session_state["df_untagged"] = df_untagged
    st.session_state["df_tag_missing"] = df_missing
    return df_tagged, df_untagged, df_missing

# ensure subsets exist if a df was already loaded in session_state (app reload)
if df is not None and "df_tagged" not in st.session_state:
    try:
        update_tagged_subsets(df, tag_col="Tagged")
    except Exception:
        # leave session_state unchanged on failure
        pass

# expose local variables for use in tabs (will be empty DataFrames if not present)
df_tagged = st.session_state.get("df_tagged", pd.DataFrame())
df_untagged = st.session_state.get("df_untagged", pd.DataFrame())
df_tag_missing = st.session_state.get("df_tag_missing", pd.DataFrame())

with st.sidebar:
    st.header("Upload CSV")

    uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])
    if uploaded_file is not None:
        try:
            content = uploaded_file.getvalue().decode("utf-8", errors="replace")
            # Always parse as comma-delimited CSV
            df = pd.read_csv(StringIO(content), sep=",", engine="python")

            # If parsed into a single column whose header contains commas, rebuild columns from that header
            if df.shape[1] == 1:
                col0 = df.columns[0]
                if isinstance(col0, str) and "," in col0:
                    parts = [c.strip() for c in col0.split(",")]
                    if df.shape[0] == 0 or df.iloc[:,0].isnull().all():
                        df = pd.DataFrame(columns=parts)
                    else:
                        rows = [r[0].split(",") for r in df.values.tolist()]
                        df = pd.DataFrame(rows, columns=parts[:len(rows[0])])

            st.session_state["df"] = df
            # compute and persist subsets immediately after upload
            update_tagged_subsets(df, tag_col="Tagged")
            st.success(f"Loaded CSV — {df.shape[0]} rows × {df.shape[1]} cols (parsed with sep=',')")
        except Exception as e:
            st.error(f"Error reading CSV: {e}")

    # --- Add interactive filters for Visualization tab ---
    df_for_filters = st.session_state.get("df")
    if df_for_filters is None or df_for_filters.empty:
        service_sel = []
        region_sel = []
        dept_sel = []
    else:
        # Service filter
        if "Service" in df_for_filters.columns:
            service_opts = sorted(df_for_filters["Service"].dropna().astype(str).unique().tolist())
            service_sel = st.multiselect("Filter: Service", options=service_opts, default=service_opts)
        else:
            service_sel = []

        # Region filter
        if "Region" in df_for_filters.columns:
            region_opts = sorted(df_for_filters["Region"].dropna().astype(str).unique().tolist())
            region_sel = st.multiselect("Filter: Region", options=region_opts, default=region_opts)
        else:
            region_sel = []

        # Department filter
        if "Department" in df_for_filters.columns:
            dept_opts = sorted(df_for_filters["Department"].dropna().astype(str).unique().tolist())
            dept_sel = st.multiselect("Filter: Department", options=dept_opts, default=dept_opts)
        else:
            dept_sel = []

# new helper: return three DataFrames (tagged, untagged, missing)
def get_tagged_subsets(df: pd.DataFrame, tag_col: str = "Tagged",
                       tagged_values=None, untagged_values=None):
    if tagged_values is None:
        tagged_values = {"yes", "true", "1", "tagged", "y"}
    if untagged_values is None:
        untagged_values = {"no", "false", "0", "untagged", "n"}

    if tag_col not in df.columns:
        # return empty DataFrames with same columns
        empty = pd.DataFrame(columns=df.columns)
        return empty.copy(), empty.copy(), empty.copy()

    # identify missing (NaN or empty after strip)
    col_series = df[tag_col].astype(object)
    is_missing = col_series.isnull() | (col_series.astype(str).str.strip() == "")
    df_missing = df[is_missing].copy()

    remaining = df[~is_missing].copy()
    lowered = remaining[tag_col].astype(str).str.strip().str.lower()

    is_tagged = lowered.isin(tagged_values)
    is_untagged = lowered.isin(untagged_values)

    df_tagged = remaining[is_tagged].copy()
    df_untagged = remaining[is_untagged].copy()

    return df_tagged, df_untagged, df_missing

# new helper to update and persist subsets
def update_tagged_subsets(df_in: pd.DataFrame, tag_col: str = "Tagged"):
    """
    Compute tagged/untagged/missing subsets and store them in st.session_state.
    Returns (df_tagged, df_untagged, df_missing).
    """
    df_tagged, df_untagged, df_missing = get_tagged_subsets(df_in, tag_col=tag_col)
    st.session_state["df_tagged"] = df_tagged
    st.session_state["df_untagged"] = df_untagged
    st.session_state["df_tag_missing"] = df_missing
    return df_tagged, df_untagged, df_missing

# ensure subsets exist if a df was already loaded in session_state (app reload)
if df is not None and "df_tagged" not in st.session_state:
    try:
        update_tagged_subsets(df, tag_col="Tagged")
    except Exception:
        # leave session_state unchanged on failure
        pass

# expose local variables for use in tabs (will be empty DataFrames if not present)
df_tagged = st.session_state.get("df_tagged", pd.DataFrame())
df_untagged = st.session_state.get("df_untagged", pd.DataFrame())
df_tag_missing = st.session_state.get("df_tag_missing", pd.DataFrame())

with ts1:
    st.header("Data Exploration")
    if df is None:
        st.info(no_file_msg)
    else:
        if df.empty:
            st.warning("The uploaded CSV is empty.")
        else:
            #Preview first 5 rows
            st.subheader("Preview — first 5 rows")
            st.dataframe(df.head(5))

            # Show columns and shape (you don't need to pre-specify columns)
            st.markdown("**Columns in CSV:**")
            st.write(list(df.columns))
            st.markdown(f"**Shape:** {df.shape[0]} rows × {df.shape[1]} cols")

            # Missing values summary
            st.markdown("### Missing values summary")
            total_cells = df.size
            total_missing = int(df.isnull().sum().sum())
            pct_missing = (total_missing / total_cells * 100) if total_cells else 0.0
            st.write(f"Total missing cells: **{total_missing}** — {pct_missing:.2f}% of all cells")

            # Columns with most missing values (top 10)
            missing_by_col = df.isnull().sum().sort_values(ascending=False)
            top_missing = missing_by_col[missing_by_col > 0].head(10)
            if top_missing.empty:
                st.success("No missing values detected in any column.")
            else:
                df_miss = top_missing.reset_index()
                df_miss.columns = ["column", "missing_count"]
                df_miss["missing_pct"] = df_miss["missing_count"] / df.shape[0] * 100
                st.subheader("Columns with most missing values (top 10)")
                st.dataframe(safe_styler(df_miss, {"missing_count": "{:,}", "missing_pct": "{:.2}%"}))

                # bar chart
                fig = px.bar(df_miss, x="column", y="missing_count", hover_data=["missing_pct"], labels={"missing_count": "Missing count"})
                fig.update_layout(xaxis_tickangle=-45, margin={"t": 30, "b": 120})
                st.plotly_chart(fig, use_container_width=True)

            # Tagged vs Untagged comparison (use precomputed subsets from session_state)
            st.markdown("### Tagged vs Untagged")
            if "Tagged" not in df.columns:
                st.warning("Column 'Tagged' not found in the dataset.")
            else:
                # refresh subsets from session_state to ensure up-to-date values
                df_tagged = st.session_state.get("df_tagged", pd.DataFrame())
                df_untagged = st.session_state.get("df_untagged", pd.DataFrame())
                df_tag_missing = st.session_state.get("df_tag_missing", pd.DataFrame())

                total_rows = len(df)
                tagged_count = len(df_tagged)
                untagged_count = len(df_untagged)
                missing_count = len(df_tag_missing)
                other_count = total_rows - (tagged_count + untagged_count + missing_count)

                # include only non-empty buckets (exclude Missing if zero)
                rows = []
                if tagged_count > 0:
                    rows.append({"Bucket": "Tagged", "Rows": tagged_count})
                if untagged_count > 0:
                    rows.append({"Bucket": "Untagged", "Rows": untagged_count})
                if missing_count > 0:
                    rows.append({"Bucket": "Missing", "Rows": missing_count})
                if other_count > 0:
                    rows.append({"Bucket": "Other", "Rows": other_count})

                if not rows:
                    st.info("No classified tagged/untagged/other rows to display.")
                else:
                    counts_df = pd.DataFrame(rows)
                    counts_df["Pct"] = counts_df["Rows"] / (total_rows if total_rows else 1) * 100

                    st.markdown("###### Number of Tagged vs Untagged vs Missing Records:")
                    st.dataframe(safe_styler(counts_df, {"Rows": "{:,}", "Pct": "{:.2f}%"}))

                    # Bar chart
                    fig_bar = px.bar(counts_df, x="Bucket", y="Rows", color="Bucket", text="Rows",
                                     labels={"Bucket": "Tagged bucket", "Rows": "Count"})
                    fig_bar.update_layout(showlegend=False, xaxis_tickangle=-45, margin={"t": 30, "b": 80})
                    st.plotly_chart(fig_bar, use_container_width=True)

                    # Pie chart
                    fig_pie = px.pie(counts_df, names="Bucket", values="Rows", hole=0.4)
                    fig_pie.update_traces(textposition="inside", textinfo="percent+label")
                    st.plotly_chart(fig_pie, use_container_width=True)



with ts2:
    st.header("Cost Visibility")
    if df is None:
        st.info(no_file_msg)
    else:
        if df.empty:
            st.warning("The uploaded CSV is empty.")
        else:
            # determine cost column
            preferred = "MonthlyCostUSD"
            cost_col = None
            if preferred in df.columns:
                cost_col = preferred
            else:
                for c in df.columns:
                    if "cost" in c.lower():
                        cost_col = c
                        break

            if cost_col is None:
                st.warning("No cost-like column found (expected 'MonthlyCostUSD' or any column containing 'cost').")
            else:
                #helper to compute total cost for a dataframe
                def compute_total_cost(df_in, col):
                    if col not in df_in.columns or df_in.empty:
                        return 0.0
                    return pd.to_numeric(df_in[col], errors="coerce").sum(skipna=True)

                #ensure subsets are available and fresh from session_state
                df_tagged = st.session_state.get("df_tagged", pd.DataFrame())
                df_untagged = st.session_state.get("df_untagged", pd.DataFrame())
                df_tag_missing = st.session_state.get("df_tag_missing", pd.DataFrame())

                #compute totals
                total_full = compute_total_cost(df, cost_col)
                total_tagged = compute_total_cost(df_tagged, cost_col)
                total_untagged = compute_total_cost(df_untagged, cost_col)
                total_missing = compute_total_cost(df_tag_missing, cost_col)

                #counts for reference
                cnt_full = len(df)
                cnt_tagged = len(df_tagged)
                cnt_untagged = len(df_untagged)
                cnt_missing = len(df_tag_missing)

                #build summary rows, exclude Missing tag if empty
                summary_rows = [
                    {"Subset": "Full dataset", "Rows": cnt_full, "Total cost (USD)": total_full},
                    {"Subset": "Tagged", "Rows": cnt_tagged, "Total cost (USD)": total_tagged},
                    {"Subset": "Untagged", "Rows": cnt_untagged, "Total cost (USD)": total_untagged},
                ]
                if cnt_missing > 0:
                    summary_rows.append({"Subset": "Missing tag", "Rows": cnt_missing, "Total cost (USD)": total_missing})

                summary = pd.DataFrame(summary_rows)

                # add pct of total cost for context
               
                overall = total_full if total_full else 1.0
                summary["Pct of total"] = summary["Total cost (USD)"] / overall * 100

                st.subheader("Total cost summary for Tagged vs Untagged vs Missing")
                st.dataframe(safe_styler(summary, {"Rows": "{:,}", "Total cost (USD)": "${:,.2f}", "Pct of total": "{:.2f}%"}))

                # bar chart of total costs
                fig_df = summary[summary["Subset"] != "Full dataset"].copy()
                fig = px.bar(fig_df, x="Subset", y="Total cost (USD)", text="Total cost (USD)",
                             labels={"Total cost (USD)": "Total cost (USD)", "Subset": "Subset"})
                fig.update_traces(texttemplate="$%{text:.2f}", textposition="outside")
                fig.update_layout(xaxis_tickangle=-30, margin={"t": 30, "b": 80})
                st.plotly_chart(fig, use_container_width=True)

                # pie chart of total costs with total-sum annotation
                pie_df = summary[summary["Subset"] != "Full dataset"].copy()
                fig_pie = px.pie(pie_df, names="Subset", values="Total cost (USD)", hole=0.4)
                fig_pie.update_traces(textposition="inside", textinfo="percent+label",
                                      hovertemplate="%{label}<br>$%{value:.2f} (%{percent})")

                overall_total = total_full
                fig_pie.update_layout(
                    annotations=[{
                        "text": f"Total<br>${overall_total:,.2f}",
                        "showarrow": False,
                        "font": {"size": 14}
                    }],
                    margin={"t": 10, "b": 10}
                )
                st.plotly_chart(fig_pie, use_container_width=True)

                #department with highest untagged cost
                st.markdown("### Department — highest untagged cost")
                if "Department" not in df.columns:
                    st.info("Column 'Department' not found; cannot compute untagged cost by department.")
                elif df_untagged.empty:
                    st.info("No untagged records to compute department-level untagged costs.")
                else:
                    dept_costs = (
                        df_untagged
                        .assign(_cost=pd.to_numeric(df_untagged[cost_col], errors="coerce"))
                        .groupby("Department")["_cost"]
                        .sum()
                        .sort_values(ascending=False)
                    )
                    if dept_costs.empty:
                        st.info("No numeric cost values found in untagged subset.")
                    else:
                        top_dept = dept_costs.index[0]
                        top_dept_cost = float(dept_costs.iloc[0])
                        pct_of_total = (top_dept_cost / (total_full if total_full else 1.0)) * 100
                        st.write(f"Department with highest untagged cost: **{top_dept}** — **${top_dept_cost:,.2f}** ({pct_of_total:.2f}% of total)")

                        dept_df = dept_costs.reset_index()
                        dept_df.columns = ["Department", "Total untagged cost"]
                        dept_df = dept_df.head(10)
                        fig_dept = px.bar(dept_df, x="Department", y="Total untagged cost", text="Total untagged cost",
                                          labels={"Total untagged cost": "Total untagged cost (USD)"})
                        fig_dept.update_traces(texttemplate="$%{text:.2f}", textposition="outside")
                        fig_dept.update_layout(xaxis_tickangle=-30, margin={"t": 10, "b": 120})
                        st.plotly_chart(fig_dept, use_container_width=True)

                #project that consumes most cost overall 
                st.markdown("### Project — highest overall cost")
                if "Project" not in df.columns:
                    st.info("Column 'Project' not found; cannot compute project-level costs.")
                else:
                    proj_costs = (
                        df
                        .assign(_cost=pd.to_numeric(df[cost_col], errors="coerce"))
                        .groupby("Project")["_cost"]
                        .sum()
                        .sort_values(ascending=False)
                    )
                    if proj_costs.empty:
                        st.info("No numeric cost values found in dataset to compute project costs.")
                    else:
                        top_proj = proj_costs.index[0]
                        top_proj_cost = float(proj_costs.iloc[0])
                        pct_proj_of_total = (top_proj_cost / (total_full if total_full else 1.0)) * 100
                        st.write(f"Project consuming most cost overall: **{top_proj}** — **${top_proj_cost:,.2f}** ({pct_proj_of_total:.2f}% of total)")

                        proj_df = proj_costs.reset_index()
                        proj_df.columns = ["Project", "Total cost"]
                        proj_df = proj_df.head(10)
                        fig_proj = px.bar(proj_df, x="Project", y="Total cost", text="Total cost",
                                          labels={"Total cost": "Total cost (USD)"})
                        fig_proj.update_traces(texttemplate="$%{text:.2f}", textposition="outside")
                        fig_proj.update_layout(xaxis_tickangle=-30, margin={"t": 10, "b": 120})
                        st.plotly_chart(fig_proj, use_container_width=True)

                # Prod vs Dev — cost & tagging quality
                st.markdown("### Environment comparison — Prod vs Dev (cost & tagging quality)")
                if "Environment" not in df.columns:
                    st.info("Column 'Environment' not found; cannot compute environment-level comparisons.")
                else:
                    #normalize df
                    env_raw = df["Environment"].astype(str).fillna("").str.strip().str.lower()
                    env_label = np.where(env_raw.str.contains("prod"), "Prod",
                                         np.where(env_raw.str.contains("dev"), "Dev", "Other"))
                    df_env = df.copy()
                    df_env["env_label"] = env_label
                    # numeric cost
                    df_env["_cost"] = pd.to_numeric(df_env[cost_col], errors="coerce")

                    #tagging masks 
                    tagged_vals = {"yes", "true", "1", "tagged", "y"}
                    untagged_vals = {"no", "false", "0", "untagged", "n"}
                    tag_s = df_env["Tagged"].fillna("").astype(str).str.strip().str.lower()
                    is_tagged = tag_s.isin(tagged_vals)
                    is_untagged = tag_s.isin(untagged_vals)
                    is_missing_tag = tag_s == ""

                    #aggregate
                    agg = df_env.groupby("env_label").agg(
                        rows=("env_label", "size"),
                        total_cost=("_cost", "sum")
                    ).reset_index()
                    #counts and costs by tag category
                    tagged_counts = df_env[is_tagged].groupby("env_label").size().reindex(agg["env_label"], fill_value=0).values
                    untagged_counts = df_env[is_untagged].groupby("env_label").size().reindex(agg["env_label"], fill_value=0).values
                    missing_counts = df_env[is_missing_tag].groupby("env_label").size().reindex(agg["env_label"], fill_value=0).values
                    tagged_costs = df_env[is_tagged].groupby("env_label")["_cost"].sum().reindex(agg["env_label"], fill_value=0).values
                    untagged_costs = df_env[is_untagged].groupby("env_label")["_cost"].sum().reindex(agg["env_label"], fill_value=0).values
                    missing_costs = df_env[is_missing_tag].groupby("env_label")["_cost"].sum().reindex(agg["env_label"], fill_value=0).values

                    agg["tagged_count"] = tagged_counts
                    agg["untagged_count"] = untagged_counts
                    agg["missing_count"] = missing_counts
                    agg["tagged_cost"] = tagged_costs
                    agg["untagged_cost"] = untagged_costs
                    agg["missing_cost"] = missing_costs

                    #focus on Prod and Dev rows
                    envs = agg[agg["env_label"].isin(["Prod", "Dev"])].copy()
                    if envs.empty:
                        st.info("No Prod or Dev environment rows found in data.")
                    else:
                        #tagging quality metrics
                        envs["pct_tagged_records"] = envs["tagged_count"] / envs["rows"] * 100
                        envs["pct_tagged_cost"] = envs["tagged_cost"] / (envs["total_cost"].replace(0, np.nan)) * 100
                        envs["pct_tagged_cost"] = envs["pct_tagged_cost"].fillna(0)

                        #display table
                        disp = envs[[
                            "env_label", "rows", "total_cost", "tagged_count", "untagged_count", "missing_count",
                            "tagged_cost", "untagged_cost", "missing_cost", "pct_tagged_records", "pct_tagged_cost"
                        ]].rename(columns={
                            "env_label": "Environment", "rows": "Rows", "total_cost": "Total cost (USD)",
                            "tagged_count": "Tagged rows", "untagged_count": "Untagged rows", "missing_count": "Missing rows",
                            "tagged_cost": "Tagged cost", "untagged_cost": "Untagged cost", "missing_cost": "Missing cost",
                            "pct_tagged_records": "% Tagged (rows)", "pct_tagged_cost": "% Tagged (cost)"
                        })
                        st.subheader("Prod vs Dev summary")
                        st.dataframe(disp.style.format({
                            "Rows": "{:,}",
                            "Total cost (USD)": "${:,.2f}",
                            "Tagged rows": "{:,}",
                            "Untagged rows": "{:,}",
                            "Missing rows": "{:,}",
                            "Tagged cost": "${:,.2f}",
                            "Untagged cost": "${:,.2f}",
                            "Missing cost": "${:,.2f}",
                            "% Tagged (rows)": "{:.2f}%",
                            "% Tagged (cost)": "{:.2f}%"
                        }))

                        # stacked cost bar (tagged vs untagged vs missing)
                        stacked_df = envs[["env_label", "tagged_cost", "untagged_cost", "missing_cost"]].rename(
                            columns={"env_label": "Environment", "tagged_cost": "Tagged cost",
                                     "untagged_cost": "Untagged cost", "missing_cost": "Missing cost"})
                        fig_stack = px.bar(stacked_df.melt(id_vars="Environment", var_name="Category", value_name="Cost"),
                                           x="Environment", y="Cost", color="Category", text="Cost",
                                           labels={"Cost": "Cost (USD)"})
                        fig_stack.update_traces(texttemplate="$%{text:.2f}", textposition="inside")
                        fig_stack.update_layout(barmode="stack", xaxis_tickangle=-20, margin={"t": 10, "b": 120})
                        st.plotly_chart(fig_stack, use_container_width=True)

                        # Pie chart: Prod vs Dev share of overall total cost
                        pie_env_df = envs[envs["env_label"].isin(["Prod", "Dev"])][["env_label", "total_cost"]].copy()
                        if pie_env_df["total_cost"].sum() <= 0:
                            st.info("No positive cost found for Prod/Dev to display pie chart.")
                        else:
                            fig_env_pie = px.pie(
                                pie_env_df,
                                names="env_label",
                                values="total_cost",
                                hole=0.4,
                                title="Prod vs Dev — share of overall total cost"
                            )
                            fig_env_pie.update_traces(
                                textinfo="percent+label",
                                hovertemplate="%{label}<br>$%{value:.2f} (%{percent})"
                            )
                            #central annotation with overall total (use total_full from earlier)
                            fig_env_pie.update_layout(
                                xaxis_tickangle=-45, margin={"t": 30, "b": 120}
                            )
                            st.plotly_chart(fig_env_pie, use_container_width=True)
                        
with ts3:
    st.header("Tagging Compliance")
    if df is None:
        st.info(no_file_msg)
    else:
        if df.empty:
            st.warning("The uploaded CSV is empty.")
        else:
            st.markdown("### Tag Completeness per resource")

            #default candidate tag columns
            candidate_tags = ["Department", "Project", "Environment", "Owner", "CostCenter", "CreatedBy"]
            present_defaults = [c for c in candidate_tags if c in df.columns]

            #allow user to select which columns count as tags (defaults to sensible picks)
            tag_cols = st.multiselect(
                "Select columns for completeness scoring",
                options=df.columns.tolist(),
                default=present_defaults
            )

            if not tag_cols:
                st.info("Select one or more columns to compute tag completeness.")
            else:
                #compute boolean DataFrame: True if non-empty (not null and not blank after strip)
                bool_non_empty = df[tag_cols].astype(str).apply(lambda col: col.str.strip() != "")
                #treat original NaNs as empty as well
                bool_non_empty = bool_non_empty & df[tag_cols].notnull()

                #completeness score (# non-empty tags) and percentage
                score_series = bool_non_empty.sum(axis=1).astype(int)
                max_tags = len(tag_cols)
                pct_series = score_series / (max_tags if max_tags else 1) * 100

                #attach to a copy for display / session reuse
                df_score = df.copy()
                df_score["Tag Completeness Score"] = score_series
                df_score["Tag Completeness %"] = pct_series.round(2)

                #persist for reuse
                st.session_state["df_with_tag_score"] = df_score

                #show overall distribution
                st.write(f"Computed completeness across {max_tags} tag columns.")
                st.dataframe(safe_styler(df_score[["Tag Completeness Score", "Tag Completeness %"]].describe().T, {"count":"{:,}", "mean":"{:.2f}", "std":"{:.2f}"}))

                #top 5 resources with lowest completeness
                res_id_col = df.columns[0]
                st.subheader("Top 5 resources with lowest tag completeness (worst)")
                worst5 = df_score.sort_values(["Tag Completeness Score", "Tag Completeness %"], ascending=[True, True]).head(5)

                worst5 = worst5.loc[:, ~worst5.columns.duplicated()]

                desired = [res_id_col] + tag_cols + ["Tag Completeness Score", "Tag Completeness %"]
                display_cols = [c for c in desired if c in worst5.columns]

                if not display_cols:
                    st.dataframe(worst5.reset_index(drop=True).style.format({"Tag Completeness %": "{:.2f}%"}))
                else:
                    st.dataframe(safe_styler(worst5.loc[:, display_cols].reset_index(drop=True), {"Tag Completeness %": "{:.2f}%"}))

                st.subheader("Most frequently missing tag fields")
                missing_counts = (~bool_non_empty).sum().sort_values(ascending=False)
                missing_df = missing_counts[missing_counts > 0].reset_index()
                missing_df.columns = ["tag_field", "missing_count"]
                if missing_df.empty:
                    st.success("No missing values found in selected tag fields.")
                else:
                    missing_df["missing_pct"] = missing_df["missing_count"] / len(df) * 100
                    st.dataframe(safe_styler(missing_df, {"missing_count": "{:,}", "missing_pct": "{:.2f}%"}))
                    fig_missing = px.bar(missing_df, x="tag_field", y="missing_count", hover_data=["missing_pct"])
                    fig_missing.update_layout(xaxis_tickangle=-45, margin={"t": 10, "b": 120})
                    st.plotly_chart(fig_missing, use_container_width=True)

                st.subheader("Untagged resources and costs")
                if "Tagged" not in df.columns:
                    st.warning("Column 'Tagged' not found; cannot list untagged resources.")
                else:
                    tagged_lower = df["Tagged"].fillna("").astype(str).str.strip().str.lower()
                    untagged_values = {"no", "false", "0", "untagged", "n"}
                    mask_untagged = tagged_lower.isin(untagged_values)
                    df_untagged_list = df[mask_untagged].copy()

                    preferred_cost = "MonthlyCostUSD"
                    cost_col_local = preferred_cost if preferred_cost in df.columns else next((c for c in df.columns if "cost" in c.lower()), None)

                    res_id_col = "ResourceID" if "ResourceID" in df.columns else df.columns[0]

                    if cost_col_local:
                        df_untagged_list["_cost_numeric"] = pd.to_numeric(df_untagged_list[cost_col_local], errors="coerce")
                        st.write("Showing untagged resources with cost information")
                        display_col = "_cost_numeric"
                        # show first column as resource id (do not special-case ResourceID)
                        res_id_col = df.columns[0]
                        show_cols = [res_id_col, display_col] if res_id_col != display_col else [res_id_col]
                    else:
                        st.write("Showing untagged resources (no cost column detected)")
                        res_id_col = df.columns[0]
                        show_cols = [res_id_col]

                    if df_untagged_list.empty:
                        st.info("No untagged resources found.")
                    else:
                        display_df = df_untagged_list[show_cols + [c for c in df_untagged_list.columns if c in tag_cols]].reset_index(drop=True)
                        fmt_map = {}
                        if cost_col_local:
                            display_df = display_df.rename(columns={display_col: cost_col_local})
                            fmt_map = {cost_col_local: "${:,.2f}"}
                        st.dataframe(safe_styler(display_df, fmt_map))

                        #export untagged resources to CSV file and provide download
                        try:
                            #write to local file named 'untagged.csv'
                            df_untagged_list.to_csv("untagged.csv", index=False)
                        except Exception:
                            #ignore file-write errors but still offer download
                            pass
                        csv_bytes = df_untagged_list.to_csv(index=False).encode("utf-8")
                        st.download_button("Download untagged resources as CSV", data=csv_bytes, file_name="untagged.csv", mime="text/csv")

with ts4:
    st.header("Visualization Dashboard")
    if df is None:
        st.info(no_file_msg)
    else:
        if df.empty:
            st.warning("The uploaded CSV is empty.")
        else:
            #apply sidebar filters 
            filtered = df.copy()
            try:
                svc_sel = service_sel  
                reg_sel = region_sel
                dpt_sel = dept_sel
            except NameError:
                svc_sel = []
                reg_sel = []
                dpt_sel = []

            if svc_sel:
                if "Service" in filtered.columns:
                    filtered = filtered[filtered["Service"].astype(str).isin(svc_sel)]
            if reg_sel:
                if "Region" in filtered.columns:
                    filtered = filtered[filtered["Region"].astype(str).isin(reg_sel)]
            if dpt_sel:
                if "Department" in filtered.columns:
                    filtered = filtered[filtered["Department"].astype(str).isin(dpt_sel)]

            #detect cost column 
            preferred = "MonthlyCostUSD"
            cost_col_local = preferred if preferred in filtered.columns else next((c for c in filtered.columns if "cost" in c.lower()), None)
            if cost_col_local:
                filtered["_cost"] = pd.to_numeric(filtered[cost_col_local], errors="coerce").fillna(0.0)
            else:
                filtered["_cost"] = 0.0

            #pie chart: tagged vs untagged resource counts
            st.subheader("Tagged vs Untagged (resource counts)")
            if "Tagged" not in filtered.columns:
                st.info("Column 'Tagged' not found in filtered data.")
            else:
                tag_s = filtered["Tagged"].fillna("").astype(str).str.strip().str.lower()
                tagged_vals = {"yes", "true", "1", "tagged", "y"}
                untagged_vals = {"no", "false", "0", "untagged", "n"}
                counts = {
                    "Tagged": int(tag_s.isin(tagged_vals).sum()),
                    "Untagged": int(tag_s.isin(untagged_vals).sum()),
                    "Missing": int((tag_s == "").sum())
                }
                #include Other if exists
                other = len(filtered) - (counts["Tagged"] + counts["Untagged"] + counts["Missing"])
                if other > 0:
                    counts["Other"] = int(other)
                counts_df = pd.DataFrame([{"label": k, "count": v} for k, v in counts.items() if v > 0])
                if counts_df.empty:
                    st.info("No resources to display in Tagged vs Untagged pie.")
                else:
                    fig_tag_pie = px.pie(counts_df, names="label", values="count", hole=0.4,
                                         title="Tagged vs Untagged (percentage of number out of total)")
                    fig_tag_pie.update_traces(textposition="inside", textinfo="percent+label",
                                              hovertemplate="%{label}<br>%{value} resources (%{percent})")
                    st.plotly_chart(fig_tag_pie, use_container_width=True)

            #bar chart: cost per Department by tagging status 
            st.subheader("Department cost by tagging status")
            if "Department" not in filtered.columns:
                st.info("Column 'Department' not found; cannot show department breakdown.")
            elif filtered.empty:
                st.info("No rows after filtering.")
            else:
                #categorize each row by tag_label
                tag_col_series = filtered["Tagged"].fillna("").astype(str).str.strip().str.lower() if "Tagged" in filtered.columns else pd.Series([""] * len(filtered), index=filtered.index)
                def tag_label_fn(x):
                    x = x or ""
                    x = x.strip().lower()
                    if x in tagged_vals:
                        return "Tagged"
                    if x in untagged_vals:
                        return "Untagged"
                    if x == "":
                        return "Missing"
                    return "Other"
                filtered["tag_label"] = tag_col_series.apply(tag_label_fn)
                dept_group = filtered.groupby(["Department", "tag_label"])["_cost"].sum().reset_index()
                if dept_group.empty:
                    st.info("No numeric cost found for departments.")
                else:
                    fig_dept_group = px.bar(dept_group, x="Department", y="_cost", color="tag_label", barmode="group",
                                            labels={"_cost": "Total cost (USD)", "tag_label": "Tag status"})
                    fig_dept_group.update_traces(texttemplate="$%{y:,.2f}", textposition="outside")
                    fig_dept_group.update_layout(xaxis_tickangle=-30, margin={"t": 30, "b": 120})
                    st.plotly_chart(fig_dept_group, use_container_width=True)

            #horizontal bar chart: total cost per Service
            st.subheader("Total cost per Service")
            if "Service" not in filtered.columns:
                st.info("Column 'Service' not found; cannot compute service-level costs.")
            else:
                svc_costs = filtered.groupby("Service")["_cost"].sum().reset_index().sort_values("_cost", ascending=True)
                if svc_costs["_cost"].sum() <= 0:
                    st.info("No positive service costs to display.")
                else:
                    fig_svc = px.bar(svc_costs, x="_cost", y="Service", orientation="h", text="_cost",
                                     labels={"_cost": "Total cost (USD)"})
                    fig_svc.update_traces(texttemplate="$%{text:.2f}", textposition="outside")
                    fig_svc.update_layout(margin={"t": 10, "b": 120})
                    st.plotly_chart(fig_svc, use_container_width=True)

            #environment cost visualization (Prod/Dev/Test)
            st.subheader("Cost by Environment (Prod / Dev / Test)")
            if "Environment" not in filtered.columns:
                st.info("Column 'Environment' not found; cannot compute environment-level costs.")
            else:
                env_raw = filtered["Environment"].astype(str).fillna("").str.strip().str.lower()
                env_label = np.where(env_raw.str.contains("prod"), "Prod",
                                     np.where(env_raw.str.contains("dev"), "Dev",
                                              np.where(env_raw.str.contains("test"), "Test", "Other")))
                env_df = filtered.copy()
                env_df["env_label"] = env_label
                env_costs = env_df.groupby("env_label")["_cost"].sum().reset_index()
                env_costs = env_costs[env_costs["_cost"] > 0]
                if env_costs.empty:
                    st.info("No positive environment costs to display.")
                else:
                    fig_env = px.pie(env_costs, names="env_label", values="_cost", hole=0.4, title="Environment cost share")
                    fig_env.update_traces(textposition="inside", textinfo="percent+label",
                                          hovertemplate="%{label}<br>$%{value:.2f} (%{percent})")
                    overall_total = env_costs["_cost"].sum()
                    fig_env.update_layout(annotations=[{"text": f"Total<br>${overall_total:,.2f}", "showarrow": False, "font": {"size": 14}}], margin={"t": 40, "b": 40})
                    st.plotly_chart(fig_env, use_container_width=True)

with ts5:
    st.header("Tag Rec. Workflow")
    if df is None:
        st.info(no_file_msg)
    else: 
        if df.empty:
            st.warning("The uploaded CSV is empty.")
        else:
            # --- Editable untagged table ---
            st.subheader("Edit untagged resources and download updated CSV")

            #include all rows where Tagged is NOT a positive "yes" (case-insensitive)
            tagged_lower = df["Tagged"].fillna("").astype(str).str.strip().str.lower() if "Tagged" in df.columns else pd.Series([""] * len(df), index=df.index)
            positive_tagged = {"yes", "true", "1", "tagged", "y"}  # treat these as "Tagged"
            mask_not_tagged = ~tagged_lower.isin(positive_tagged)

            #build editable dataframe of all rows where Tagged != yes (case-insensitive)
            df_untagged_edit = df[mask_not_tagged].copy().reset_index(drop=True)

            if df_untagged_edit.empty:
                 st.info("No untagged resources to edit.")
            else:
                 #show editable table
                edited = st.data_editor(df_untagged_edit, num_rows="dynamic", use_container_width=True, key="untagged_editor")

                #detect cost column for formatting and downstream calculations
                preferred_cost = "MonthlyCostUSD"
                cost_col = preferred_cost if preferred_cost in df.columns else next((c for c in df.columns if "cost" in c.lower()), None)
                if cost_col:
                    edited["_cost_numeric"] = pd.to_numeric(edited.get(cost_col, pd.Series([None]*len(edited))), errors="coerce")
                else:
                    edited["_cost_numeric"] = 0.0

                edited_csv = edited.to_csv(index=False).encode("utf-8")
                st.download_button("Download edited untagged subset CSV", data=edited_csv, file_name="untagged_edited.csv", mime="text/csv")

                # build edited full dataset by replacing original not-tagged rows using positional mapping
                orig_full = df.copy()
                orig_not_tagged_idx = orig_full[mask_not_tagged].index.tolist()
                if len(orig_not_tagged_idx) == len(edited):
                    edited_full = orig_full.copy()
                    for i, idx in enumerate(orig_not_tagged_idx):
                        for col in edited.columns:
                            edited_full.at[idx, col] = edited.iloc[i][col]
                else:
                    # warn if cannot be merged safely
                    st.warning("Edited subset cannot be merged into full dataset automatically (row count mismatch). You may download edited subset only.")
                    edited_full = None

                #download buttons for original df and efited if available
                if edited_full is not None:
                    try:
                        csv_full = edited_full.to_csv(index=False).encode("utf-8")
                        st.download_button("Download edited full dataset CSV", data=csv_full, file_name="dataset_edited_full.csv", mime="text/csv")
                    except Exception:
                        pass

                #recompute costs to compare them (original vs edited)
                def compute_cost_summary(df_in, cost_col_name):
                    
                    if cost_col_name and cost_col_name in df_in.columns:
                        costs = pd.to_numeric(df_in[cost_col_name], errors="coerce")
                    else:
                        costs = pd.Series([0.0]*len(df_in))
                    total_full_local = costs.sum(skipna=True)
                    tag_s_local = df_in["Tagged"].fillna("").astype(str).str.strip().str.lower() if "Tagged" in df_in.columns else pd.Series([""]*len(df_in))
                    tagged_count_mask = tag_s_local.isin({"yes","true","1","tagged","y"})
                    untagged_count_mask = tag_s_local.isin({"no","false","0","untagged","n"})
                    missing_mask = tag_s_local == ""
                    total_tagged = costs[tagged_count_mask].sum(skipna=True)
                    total_untagged = costs[untagged_count_mask].sum(skipna=True)
                    total_missing = costs[missing_mask].sum(skipna=True)
                    return {
                        "total_full": float(total_full_local),
                        "total_tagged": float(total_tagged),
                        "total_untagged": float(total_untagged),
                        "total_missing": float(total_missing),
                    }

                orig_summary = compute_cost_summary(orig_full, cost_col)
                edited_summary = compute_cost_summary(edited_full, cost_col) if edited_full is not None else None

                #comparison Table
                comp_rows = []
                metrics = [("Total (all)", "total_full"), ("Tagged total", "total_tagged"), ("Untagged total", "total_untagged"), ("Missing total", "total_missing")]
                for label, key in metrics:
                    orig_val = orig_summary.get(key, 0.0)
                    edited_val = edited_summary.get(key, 0.0) if edited_summary is not None else np.nan
                    delta = (edited_val - orig_val) if edited_summary is not None else np.nan
                    pct = (delta / orig_val * 100) if (edited_summary is not None and orig_val) else np.nan
                    comp_rows.append({"metric": label, "original": orig_val, "edited": edited_val, "delta": delta, "delta_pct": pct})

                comp_df = pd.DataFrame(comp_rows).set_index("metric")
                st.subheader("Cost visibility — original vs edited (USD)")
                #formatting functions
                def fmt_currency(x):
                    return f"${x:,.2f}" if pd.notnull(x) else "N/A"
                def fmt_delta_pct(x):
                    return f"{x:.2f}%" if pd.notnull(x) else "N/A"

                #currency format using pandas 
                display_df = comp_df.copy()
                display_df["original"] = display_df["original"].astype(float)
                display_df["edited"] = display_df["edited"].astype(float)
                display_df["delta"] = display_df["delta"].astype(float)
                display_df["delta_pct"] = display_df["delta_pct"].astype(float)
                st.dataframe(safe_styler(display_df, {"original": "${:,.2f}", "edited": "${:,.2f}", "delta": "${:,.2f}", "delta_pct": "{:.2f}%"}))

with conclusion:
    st.header("Conclusion")
    st.markdown("""
    By tagging your cloud resources effectively, you can gain better visibility into cost allocation, improve governance, and streamline operations. This tool helps identify gaps in tagging compliance and highlights areas where cost optimization can be achieved through improved tagging practices.
    
    Charts provided in the Visualization Dashboard offer insights into how different departments and environments contribute to overall costs, helping users identify needed targeted actions to enhance tagging strategies, leading to more efficient cloud resource management.
                
    Filtering options in the sidebar allow for focused analysis on specific services, regions, or departments, enabling tailored insights that align with organizational priorities.
    Regularly reviewing and updating tagging policies based on the insights gained from this tool can lead to significant improvements in cost management and resource organization over time.
    """)