"""Detailed evaluation of each model, using the figures and reports saved by the project."""

import altair as alt
import pandas as pd
import streamlit as st

import utils

utils.page_header("Model Evaluation",
                  "Confusion matrices, classification reports and learning curves saved during each model's evaluation.",
                  tag="EVALUATION")

names = {spec.name: key for key, spec in utils.MODELS.items()}
choice = st.segmented_control("Model", list(names), default=list(names)[0], selection_mode="single")
if choice is None:
    st.info("Select a model to see its evaluation.")
    st.stop()
key = names[choice]
spec = utils.MODELS[key]
report = utils.read_report(str(spec.report))

st.markdown(f"### {spec.name}")
st.caption(f"{spec.subtitle} · Report: `{spec.report.relative_to(utils.ROOT).as_posix()}`")

if report is None:
    st.warning("The saved evaluation report for this model was not found, so its metrics cannot be shown.",
               icon=":material/warning:")
else:
    columns = st.columns(4)
    values = [("Accuracy", report["accuracy"], report["accuracy_decimals"]),
              ("Precision (macro)", report["precision"], report["metric_decimals"]),
              ("Recall (macro)", report["recall"], report["metric_decimals"]),
              ("F1-score (macro)", report["f1"], report["metric_decimals"])]
    for column, (label, value, decimals) in zip(columns, values):
        with column:
            utils.metric_card(label, utils.fmt_pct(value, decimals), f"Test set · {utils.test_set_note(report)}",
                              accent=spec.color)

st.write("")
tabs = st.tabs([":material/grid_on: Confusion matrix", ":material/table: Classification report",
                ":material/show_chart: Training curves"])

with tabs[0]:
    left, right = st.columns([1.1, 1], gap="large")
    with left:
        if spec.confusion_png.is_file():
            st.image(str(spec.confusion_png), caption="Confusion matrix saved by the project (test set)",
                     width="stretch")
        else:
            st.info("No confusion matrix figure was saved for this model.")
    with right:
        st.markdown("**How to read it**")
        st.write("Rows are the true classes and columns are the predicted classes. Numbers on the diagonal are "
                 "correct predictions; every other cell is a specific kind of mistake.")
        if report is not None and report["confusion"] is not None:
            matrix = report["confusion"]
            st.dataframe(matrix, width="stretch")
            errors = matrix.copy()
            for name in errors.index:
                errors.loc[name, name] = 0
            true_cls, pred_cls = errors.stack().idxmax()
            st.caption(f"Most common mistake in the saved report: {errors.loc[true_cls, pred_cls]} "
                       f"{true_cls} images predicted as {pred_cls}.")
        elif key == "svm":
            st.caption("The SVM notebook saved its confusion matrix only as a figure, shown on the left.")

with tabs[1]:
    if report is None:
        st.info("No classification report is available.")
    else:
        per_class = report["per_class"].copy()
        decimals = report["metric_decimals"]
        shown = per_class.assign(**{c: per_class[c].map(lambda v: utils.fmt_pct(v, decimals))
                                    for c in ["Precision", "Recall", "F1-score"]})
        st.dataframe(shown, hide_index=True, width="stretch")
        long = per_class.melt(id_vars="Class", value_vars=["Precision", "Recall", "F1-score"],
                              var_name="Metric", value_name="Score")
        chart = alt.Chart(long).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
            x=alt.X("Class:N", sort=list(utils.CLASS_LABELS.values()), title=None, axis=alt.Axis(labelAngle=0)),
            xOffset=alt.XOffset("Metric:N", sort=["Precision", "Recall", "F1-score"]),
            y=alt.Y("Score:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%", title=None)),
            color=alt.Color("Metric:N", scale=alt.Scale(range=["#0F2A3D", "#2E86AB", "#7FC8C2"]),
                            legend=alt.Legend(orient="top", title=None)),
            tooltip=["Class", "Metric", alt.Tooltip("Score:Q", format=".2%")],
        ).properties(height=300, title="Per-class precision, recall and F1-score")
        st.altair_chart(chart, width="stretch")
        with st.expander("Original report file"):
            st.code(report["text"], language=None)

with tabs[2]:
    history = utils.read_history(str(spec.history_csv) if spec.history_csv else None)
    if key == "svm":
        st.info("Learning curves do not apply to this SVM: it is fitted in one step on the HOG features, "
                "not trained over epochs.", icon=":material/info:")
    elif history is None:
        st.info("No training history was saved for this model.")
    else:
        selected = utils.selected_validation(spec)
        if selected:
            a, b, c = st.columns(3)
            with a:
                utils.metric_card("Validation accuracy", f"{selected['val_accuracy']:.2%}",
                                  f"Epoch {selected['epoch']} (saved model)", accent=spec.color)
            with b:
                utils.metric_card("Validation loss", f"{selected['val_loss']:.4f}", "Same epoch", accent=spec.color)
            with c:
                utils.metric_card("Training time", utils.training_time(key) or "Not recorded",
                                  "As recorded by the project", accent=spec.color)
            st.caption(f"The saved model is the epoch with the {selected['rule']}. These are validation results, "
                       "not test results.")
        frame = history.reset_index()
        for metric, title in [("accuracy", "Accuracy"), ("loss", "Loss")]:
            if metric not in frame or f"val_{metric}" not in frame:
                continue
            long = frame.melt(id_vars="epoch", value_vars=[metric, f"val_{metric}"], var_name="Split",
                              value_name=title).dropna()
            long["Split"] = long["Split"].map({metric: "Training", f"val_{metric}": "Validation"})
            line = alt.Chart(long).mark_line(point=True).encode(
                x=alt.X("epoch:Q", title="Epoch", axis=alt.Axis(tickMinStep=1)),
                y=alt.Y(f"{title}:Q", title=title, scale=alt.Scale(zero=False),
                        axis=alt.Axis(format="%" if metric == "accuracy" else ".2f")),
                color=alt.Color("Split:N", scale=alt.Scale(domain=["Training", "Validation"],
                                                           range=["#0F2A3D", "#E4572E"]),
                                legend=alt.Legend(orient="top", title=None)),
                tooltip=["epoch", "Split", alt.Tooltip(f"{title}:Q", format=".4f")],
            ).properties(height=280, title=f"Training and validation {title.lower()}")
            st.altair_chart(line, width="stretch")
        if key == "tensorflow":
            st.caption("Epoch 0 is the frozen VGG16 model before fine-tuning (validation only).")
        if spec.curves_png and spec.curves_png.is_file():
            with st.expander("Original figure saved by the notebook"):
                st.image(str(spec.curves_png), width="stretch")

st.write("")
utils.disclaimer_box()
