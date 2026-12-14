"""Side-by-side comparison of the three models, using the project's saved results."""

import altair as alt
import pandas as pd
import streamlit as st

import utils

utils.page_header("Model Comparison",
                  "Test-set performance of the three trained models, read from the project's saved evaluation reports.",
                  tag="EVALUATION")

METRICS = [("accuracy", "Accuracy"), ("precision", "Precision"), ("recall", "Recall"), ("f1", "F1-score")]

# ---------------------------------------------------------------- collect saved results
rows, missing = [], []
for key, spec in utils.MODELS.items():
    report = utils.read_report(str(spec.report))
    if report is None:
        missing.append(spec.name)
        continue
    rows.append({"key": key, "Model": spec.name, "Approach": spec.subtitle, "color": spec.color,
                 "Test images": utils.test_set_note(report),
                 **{label: report[metric] for metric, label in METRICS},
                 "acc_dec": report["accuracy_decimals"], "met_dec": report["metric_decimals"],
                 "Training time": utils.training_time(key) or "Not recorded"})
if missing:
    st.warning(f"Saved evaluation results were not found for: {', '.join(missing)}.", icon=":material/warning:")
if not rows:
    st.error("No evaluation results are available.")
    st.stop()

results = pd.DataFrame(rows)
best = results.loc[results["Accuracy"].idxmax()]

# ---------------------------------------------------------------- headline
columns = st.columns(len(results))
for column, (_, row) in zip(columns, results.iterrows()):
    with column:
        utils.metric_card(row["Model"], utils.fmt_pct(row["Accuracy"], row["acc_dec"]),
                          f"Test accuracy · macro F1 {utils.fmt_pct(row['F1-score'], row['met_dec'])}",
                          accent=row["color"], best=row["key"] == best["key"])
st.success(f"**Best model on the test set: {best['Model']}** with {utils.fmt_pct(best['Accuracy'], best['acc_dec'])} "
           f"accuracy and {utils.fmt_pct(best['F1-score'], best['met_dec'])} macro F1-score.",
           icon=":material/emoji_events:")

# ---------------------------------------------------------------- table
st.subheader("Test-set results")
table = pd.DataFrame([{
    "Model": r["Model"],
    "Accuracy": utils.fmt_pct(r["Accuracy"], r["acc_dec"]),
    "Precision (macro)": utils.fmt_pct(r["Precision"], r["met_dec"]),
    "Recall (macro)": utils.fmt_pct(r["Recall"], r["met_dec"]),
    "F1-score (macro)": utils.fmt_pct(r["F1-score"], r["met_dec"]),
    "Test images": r["Test images"],
    "Training time": r["Training time"],
} for _, r in results.iterrows()])
st.dataframe(table, hide_index=True, width="stretch")
st.caption(
    "Macro averages give every class the same weight. Values are shown with the precision they were saved with: "
    "the SVM notebook printed its per-class metrics with 2 decimals, so its precision, recall and F1 are whole "
    "percentages. **The test sets are not identical:** the CNN + DNN and TensorFlow models were evaluated on 1,584 "
    "images after exact duplicates were removed, while the SVM was evaluated on all 1,600 Testing images without "
    "duplicate removal. Training time is shown only where the project recorded it."
)

# ---------------------------------------------------------------- charts
st.subheader("Visual comparison")
long = results.melt(id_vars=["Model"], value_vars=[label for _, label in METRICS], var_name="Metric",
                    value_name="Score")
model_scale = alt.Scale(domain=list(results["Model"]), range=list(results["color"]))
grouped = alt.Chart(long).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
    x=alt.X("Metric:N", sort=[label for _, label in METRICS], title=None, axis=alt.Axis(labelAngle=0)),
    xOffset=alt.XOffset("Model:N", sort=list(results["Model"])),
    y=alt.Y("Score:Q", scale=alt.Scale(domain=[0.7, 1.0]), axis=alt.Axis(format="%", title=None)),
    color=alt.Color("Model:N", scale=model_scale, legend=alt.Legend(orient="top", title=None)),
    tooltip=["Model", "Metric", alt.Tooltip("Score:Q", format=".2%")],
).properties(height=340, title="All metrics (y-axis starts at 70% to make differences visible)")
st.altair_chart(grouped, width="stretch")


def metric_chart(label: str) -> alt.Chart:
    best_value = results[label].max()
    frame = results.assign(Best=results[label] == best_value)
    base = alt.Chart(frame).encode(
        y=alt.Y("Model:N", sort=list(results["Model"]), title=None),
        x=alt.X(f"{label}:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%", title=None)),
    )
    bars = base.mark_bar(cornerRadiusEnd=4, height=24).encode(
        color=alt.Color("Model:N", scale=model_scale, legend=None),
        opacity=alt.condition("datum.Best", alt.value(1.0), alt.value(0.55)),
        tooltip=["Model", alt.Tooltip(f"{label}:Q", format=".2%")])
    text = base.mark_text(align="left", dx=4, fontSize=12).encode(text=alt.Text(f"{label}:Q", format=".2%"))
    return (bars + text).properties(height=150, title=f"{label} comparison")


left, right = st.columns(2, gap="large")
for index, (_, label) in enumerate(METRICS):
    with (left if index % 2 == 0 else right):
        st.altair_chart(metric_chart(label), width="stretch")
st.caption("The strongest bar in each chart is the best model for that metric.")

# ---------------------------------------------------------------- validation
st.subheader("Validation results (not test results)")
st.write("Validation images come from the Training folder and were used to choose the saved epoch. "
         "They are reported separately because they are not unseen test data.")
validation_rows = []
for key, spec in utils.MODELS.items():
    selected = utils.selected_validation(spec)
    if selected:
        validation_rows.append({"Model": spec.name, "Validation accuracy": f"{selected['val_accuracy']:.2%}",
                                "Validation loss": f"{selected['val_loss']:.4f}",
                                "Saved epoch": f"{selected['epoch']} of {selected['epochs']}",
                                "Selection rule": selected["rule"]})
    else:
        validation_rows.append({"Model": spec.name, "Validation accuracy": "Not available",
                                "Validation loss": "—", "Saved epoch": "—",
                                "Selection rule": "No validation split: trained once on all 5,600 Training images"})
st.dataframe(pd.DataFrame(validation_rows), hide_index=True, width="stretch")
st.caption("Validation results are read from each model's saved training history (CSV).")

# ---------------------------------------------------------------- experiments
with st.expander("Other saved experiments (not used in the app)"):
    st.caption("Earlier or alternative runs saved in the project, shown for completeness.")
    extra = []
    for name, path in utils.EXPERIMENTS.items():
        report = utils.read_report(str(path))
        if report:
            extra.append({"Experiment": name, "Accuracy": utils.fmt_pct(report["accuracy"], report["accuracy_decimals"]),
                          "Precision (macro)": utils.fmt_pct(report["precision"], report["metric_decimals"]),
                          "Recall (macro)": utils.fmt_pct(report["recall"], report["metric_decimals"]),
                          "F1-score (macro)": utils.fmt_pct(report["f1"], report["metric_decimals"]),
                          "Test images": utils.test_set_note(report)})
    if extra:
        st.dataframe(pd.DataFrame(extra), hide_index=True, width="stretch")
    else:
        st.info("No additional experiment reports were found.")

st.write("")
utils.disclaimer_box()
