from pathlib import Path
import joblib
import streamlit as st
import numpy as np
import pandas as pd

import shap
import matplotlib.pyplot as plt

CAT = [
    'hotel', 'market_segment', 'customer_type',
    'reserved_room_type', 'meal', 'arrival_date_month'
]
NUM = [
    'lead_time', 'adr', 'adults', 'children', 'babies',
    'stays_in_week_nights', 'stays_in_weekend_nights',
    'is_repeated_guest', 'previous_cancellations',
    'previous_bookings_not_canceled'
]
TARGET = 'is_canceled'

LIMITS = {
    'lead_time': 737,
    'adr': 5400,
    'adults': 55,
    'children': 10,
    'babies': 10,
    'stays_in_week_nights': 50,
    'stays_in_weekend_nights': 19,
    'is_repeated_guest': 1,
    'previous_cancellations': 26,
    'previous_bookings_not_canceled': 61
}


def features(data):
    """Build the same engineered features used by the trained model."""
    x = data[CAT + NUM].copy()
    x['total_nights'] = (
        x['stays_in_week_nights'] + x['stays_in_weekend_nights']
    )
    x['guests'] = x['adults'] + x['children'] + x['babies']
    x['quoted_total'] = x['adr'] * x['total_nights']
    return x


def score(model_bundle, data):
    """Return the model score for cancellation (positive class)."""
    x = features(data)
    expected = list(model_bundle['model'].feature_names_in_)
    if list(x.columns) != expected:
        raise ValueError(
            "The app feature columns do not match the saved model. "
            "Check that app.py and hotel_pipeline.joblib are from the same project version."
        )
    return model_bundle['model'].predict_proba(x)[:, 1]


def explain_sensitivity(model_bundle, row):
    """One-at-a-time comparison with the training reference values."""
    rows = [dict(row)]
    for column in CAT + NUM:
        changed = dict(row)
        changed[column] = model_bundle['reference'][column]
        rows.append(changed)

    probabilities = score(model_bundle, pd.DataFrame(rows))
    return pd.Series(
        probabilities[0] - probabilities[1:],
        index=CAT + NUM
    ).sort_values(key=abs, ascending=False)


def validate_row(row, model_bundle):
    for column in CAT:
        if row.get(column) not in model_bundle['schema']['levels'][column]:
            return 'Choose a valid ' + column.replace('_', ' ')

    for column in NUM:
        value = row.get(column)
        if (
            not isinstance(value, (int, float))
            or not np.isfinite(value)
            or value < 0
            or value > LIMITS[column]
            or (column != 'adr' and value != int(value))
        ):
            return 'Check ' + column.replace('_', ' ')

    if row['adults'] + row['children'] + row['babies'] == 0:
        return 'Add at least one guest.'

    return ''


def make_shap_explanation(model_bundle, booking, background):
    """Generate SHAP explanations using numeric encoding for mixed data."""

    background = background[CAT + NUM].dropna().copy()

    if len(background) == 0:
        raise ValueError("No usable background rows were found.")

    # Include the booking categories in the encoding.
    category_levels = {}

    for column in CAT:
        values = pd.concat([
            background[column].astype(str),
            booking[column].astype(str)
        ]).unique().tolist()

        category_levels[column] = values

    # Convert categorical and numerical columns to numeric values.
    def encode(frame):
        result = pd.DataFrame(index=frame.index)

        for column in CAT:
            mapping = {
                value: index
                for index, value in enumerate(category_levels[column])
            }
            result[column] = (
                frame[column].astype(str).map(mapping).astype(float)
            )

        for column in NUM:
            result[column] = pd.to_numeric(
                frame[column], errors='raise'
            ).astype(float)

        return result[CAT + NUM]

    # Decode SHAP's numeric input back to the original categories.
    def prediction_function(values):
        frame = pd.DataFrame(
            np.asarray(values),
            columns=CAT + NUM
        )

        for column in CAT:
            levels = category_levels[column]
            indexes = np.rint(
                frame[column].to_numpy()
            ).astype(int)

            indexes = np.clip(indexes, 0, len(levels) - 1)

            frame[column] = [
                levels[index] for index in indexes
            ]

        for column in NUM:
            frame[column] = frame[column].astype(float)

        return score(model_bundle, frame[CAT + NUM])

    background_sample = background.sample(
        n=min(20, len(background)),
        random_state=42
    )

    encoded_background = encode(background_sample)
    encoded_booking = encode(booking[CAT + NUM])

    explainer = shap.Explainer(
        prediction_function,
        encoded_background,
        algorithm='permutation',
        feature_names=CAT + NUM
    )

    explanation = explainer(
        encoded_booking,
        max_evals=2 * len(CAT + NUM) + 1
    )

    # Restore the original booking values for readable explanations.
    return shap.Explanation(
        values=explanation.values,
        base_values=explanation.base_values,
        data=booking[CAT + NUM].to_numpy(dtype=object),
        feature_names=CAT + NUM
    )



ROOT = Path(__file__).resolve().parent

st.set_page_config(
    page_title='Hotel Cancellation Risk Manager',
    page_icon='🏨',
    layout='wide'
)

model_path = ROOT / 'hotel_pipeline.joblib'
audit_path = ROOT / 'audit.csv'
importance_path = ROOT / 'importance.csv'
dataset_path = ROOT / 'hotel_bookings.csv'

required_files = [model_path, audit_path, importance_path, dataset_path]
missing_files = [path.name for path in required_files if not path.exists()]

if missing_files:
    st.error(
        "Missing project file(s): "
        + ", ".join(missing_files)
        + ". Upload these files to the same GitHub repository folder as app.py."
    )
    st.stop()


@st.cache_resource
def load_model(model_file, modified_time):
    return joblib.load(model_file)


@st.cache_data
def load_dataset(csv_file, modified_time):
    return pd.read_csv(csv_file)


try:
    model_bundle = load_model(
        str(model_path),
        model_path.stat().st_mtime_ns
    )
except Exception as error:
    st.error("Could not load the saved model.")
    st.exception(error)
    st.stop()

st.caption(
    f"Model: {model_bundle.get('name', 'Saved model')} | "
    f"Phase: {model_bundle.get('phase', 'Not specified')}"
)
st.title('🏨 Hotel Cancellation Risk Manager')
st.caption(
    "Decision support for reservation staff · "
    "Positive class = canceled, including no-shows"
)

review_tab, dashboard_tab, xai_tab = st.tabs([
    'Review a booking',
    'Historical dashboard',
    'Explainable AI (XAI)'
])


# ---------------------------------------------------------------------
# TAB 1: BOOKING REVIEW
# ---------------------------------------------------------------------
with review_tab:
    st.subheader('Review a new reservation')
    st.write(
        'Use information available when the reservation is made. '
        'Enter the quoted daily rate in euros.'
    )

    with st.form('booking_form'):
        columns = st.columns(3)
        row = {}

        labels = {
            'adr': 'Daily rate (€)',
            'lead_time': 'Days before arrival',
            'is_repeated_guest': 'Repeat guest (0 = no, 1 = yes)'
        }

        for index, column in enumerate(CAT + NUM):
            title = labels.get(
                column,
                column.replace('_', ' ').capitalize()
            )
            reference_value = model_bundle['reference'][column]
            target_column = columns[index % 3]

            if column in CAT:
                options = model_bundle['schema']['levels'][column]
                default_index = (
                    options.index(reference_value)
                    if reference_value in options else 0
                )
                row[column] = target_column.selectbox(
                    title,
                    options,
                    index=default_index
                )
            elif column == 'adr':
                row[column] = target_column.number_input(
                    title,
                    min_value=0.0,
                    max_value=5400.0,
                    value=float(reference_value),
                    step=1.0
                )
            else:
                row[column] = target_column.number_input(
                    title,
                    min_value=0,
                    max_value=LIMITS[column],
                    value=int(reference_value),
                    step=1
                )

        submitted = st.form_submit_button(
            'Review cancellation risk',
            type='primary'
        )

    if submitted:
        error_message = validate_row(row, model_bundle)

        if error_message:
            st.error(error_message)
        else:
            try:
                cancellation_score = float(
                    score(model_bundle, pd.DataFrame([row]))[0]
                )

                st.session_state['xai_row'] = row.copy()
                st.session_state['xai_score'] = cancellation_score

                st.metric(
                    'Cancellation risk score',
                    f'{cancellation_score:.3f}'
                )

                threshold = float(model_bundle['threshold'])
                if cancellation_score >= threshold:
                    st.warning('Flag for confirmation')
                else:
                    st.success('Standard follow-up')

                st.write(
                    f'Flag threshold: {threshold:.2f}. '
                    'This score is not a calibrated probability. '
                    'Never cancel a reservation automatically.'
                )

                sensitivity = explain_sensitivity(model_bundle, row)

                st.subheader('Booking sensitivity explanation')
                st.bar_chart(
                    sensitivity.rename('Score difference'),
                    horizontal=True
                )
                st.caption(
                    'Positive values mean the entered value raises the score '
                    'relative to the training reference. Negative values lower it. '
                    'Inputs are changed one at a time; effects may overlap.'
                )

                comparison = pd.DataFrame({
                    'Entered': pd.Series(row).astype(str),
                    'Training reference': pd.Series(
                        model_bundle['reference']
                    ).astype(str),
                    'Score difference': sensitivity
                }).loc[sensitivity.index]

                st.dataframe(comparison, use_container_width=True)

                st.info(
                    'For the SHAP explanation of this booking, open the '
                    'Explainable AI (XAI) tab.'
                )

            except Exception as error:
                st.error('Could not calculate the booking score.')
                st.exception(error)


# ---------------------------------------------------------------------
# TAB 2: HISTORICAL DASHBOARD
# ---------------------------------------------------------------------
with dashboard_tab:
    st.subheader('Held-out bookings · April–August 2017')

    try:
        audit = pd.read_csv(audit_path).rename(
            columns={'actual': TARGET, 'decision': 'predicted'}
        )
        audit['booked'] = pd.to_datetime(audit['booked'])

        hotel_options = ['All'] + sorted(audit['hotel'].dropna().unique().tolist())
        selected_hotel = st.selectbox('Hotel', hotel_options)

        if selected_hotel != 'All':
            audit = audit[audit['hotel'] == selected_hotel]

        if audit.empty:
            st.warning('No audit records are available for this selection.')
        else:
            metric_columns = st.columns(4)
            metric_values = [
                len(audit),
                int(audit['predicted'].sum()),
                f"{audit[TARGET].mean():.1%}",
                f"€{audit['adr'].mean():.2f}"
            ]
            metric_labels = [
                'Bookings', 'Flagged', 'Canceled', 'Mean daily rate'
            ]

            for column, label, value in zip(
                metric_columns, metric_labels, metric_values
            ):
                column.metric(label, value)

            monthly = audit.groupby(
                audit['booked'].dt.strftime('%Y-%m')
            )[[TARGET, 'predicted']].mean().rename(
                columns={
                    TARGET: 'Actual cancellation share',
                    'predicted': 'Flagged share'
                }
            )
            st.line_chart(monthly)

            st.caption(
                'The August arrival cutoff excludes later stays and '
                'shortens observed lead times near the end.'
            )

            st.subheader('Reservations ranked by score')
            st.dataframe(
                audit.sort_values(
                    'score', ascending=False
                )[
                    [
                        'booked', 'hotel', 'lead_time', 'adr',
                        'score', 'predicted', TARGET
                    ]
                ],
                use_container_width=True
            )

            st.subheader('From bookings to decisions')
            confusion = pd.crosstab(
                audit[TARGET], audit['predicted']
            ).reindex(
                index=[0, 1],
                columns=[0, 1],
                fill_value=0
            )

            tn, fp, fn, tp = map(
                int, confusion.to_numpy().ravel()
            )

            st.dataframe(confusion)
            st.write(
                'Rows = actual outcome, columns = model decision. '
                'Positive means cancellation.'
            )

            precision = tp / max(1, tp + fp)
            recall = tp / max(1, tp + fn)
            f1 = 2 * tp / max(1, 2 * tp + fp + fn)
            accuracy = (tp + tn) / max(1, len(audit))

            metric_columns = st.columns(4)
            metric_columns[0].metric('Precision', f'{precision:.2%}')
            metric_columns[1].metric('Recall', f'{recall:.2%}')
            metric_columns[2].metric('F1 score', f'{f1:.2%}')
            metric_columns[3].metric('Accuracy', f'{accuracy:.2%}')

    except Exception as error:
        st.error('Could not load the historical dashboard.')
        st.exception(error)


# ---------------------------------------------------------------------
# TAB 3: EXPLAINABLE AI
# ---------------------------------------------------------------------
with xai_tab:
    st.header('Explainable AI Dashboard')
    st.write(
        'Understand which booking features the model relies on globally '
        'and why an individual booking received its cancellation score.'
    )

    st.subheader('1. Global Feature Importance')

    try:
        importance = pd.read_csv(
            importance_path,
            index_col=0
        )

        if 'mean' not in importance.columns:
            st.warning(
                "The importance.csv file does not contain a 'mean' column."
            )
        else:
            global_importance = importance['mean'].sort_values(
                ascending=True
            )

            st.bar_chart(
                global_importance,
                horizontal=True
            )

            st.caption(
                'Mean decrease in validation ROC-AUC when a feature is '
                'permuted across the validation repeats. Larger positive '
                'values indicate greater measured model reliance.'
            )

            with st.expander('View feature importance values'):
                st.dataframe(
                    importance.sort_values('mean', ascending=False),
                    use_container_width=True
                )

    except Exception as error:
        st.error('Could not read global feature importance.')
        st.exception(error)

    st.divider()
    st.subheader('2. SHAP explanation for an individual booking')

    if 'xai_row' not in st.session_state:
        st.info(
            'First open Review a booking, enter a reservation, and click '
            'Review cancellation risk. Then return here to generate its SHAP explanation.'
        )
    else:
        st.metric(
            'Latest booking cancellation risk score',
            f"{st.session_state['xai_score']:.3f}"
        )

        if st.button(
            'Generate SHAP explanation',
            type='primary'
        ):
            try:
                with st.spinner(
                    'Calculating SHAP values. This may take a little while...'
                ):
                    raw_data = load_dataset(
                        str(dataset_path),
                        dataset_path.stat().st_mtime_ns
                    )

                    missing_columns = [
                        column for column in CAT + NUM
                        if column not in raw_data.columns
                    ]

                    if missing_columns:
                        raise ValueError(
                            'Dataset is missing columns: '
                            + ', '.join(missing_columns)
                        )

                    booking = pd.DataFrame(
                        [st.session_state['xai_row']]
                    )[CAT + NUM]

                    shap_values = make_shap_explanation(
                        model_bundle,
                        booking,
                        raw_data
                    )

                st.success('SHAP explanation generated.')

                st.write(
                    'Each bar shows how a feature moves this booking score '
                    'away from the model baseline. Positive SHAP values '
                    'increase the cancellation score; negative values decrease it.'
                )

                figure = plt.figure(figsize=(10, 7))
                shap.plots.waterfall(
                    shap_values[0],
                    max_display=15,
                    show=False
                )
                st.pyplot(figure, clear_figure=True)
                plt.close(figure)

                with st.expander('View SHAP values'):
                    shap_table = pd.DataFrame({
                        'Feature': CAT + NUM,
                        'Entered value': booking.iloc[0].astype(str).values,
                        'SHAP value': np.asarray(
                            shap_values.values
                        ).reshape(-1)
                    })
                    shap_table['Absolute SHAP'] = (
                        shap_table['SHAP value'].abs()
                    )
                    st.dataframe(
                        shap_table.sort_values(
                            'Absolute SHAP',
                            ascending=False
                        ),
                        use_container_width=True
                    )

            except Exception as error:
                st.error(
                    'SHAP could not generate an explanation. '
                    'Check the dependency versions and model compatibility.'
                )
                st.exception(error)

    st.divider()
    st.divider()

st.subheader('3. Domain Knowledge Comparison')

st.write(
    'The model explanations can be compared with common hotel '
    'booking patterns and domain knowledge.'
)

domain_comparison = pd.DataFrame({
    'Feature': [
        'Lead Time',
        'Previous Cancellations',
        'Market Segment',
        'ADR',
        'Repeated Guest'
    ],
    'Domain Knowledge': [
        'Longer booking lead times may be associated with changes in plans.',
        'Previous cancellations may indicate a history of booking changes.',
        'Different customer segments may show different booking behaviors.',
        'Daily room rates may influence booking decisions.',
        'Returning guests may have different booking patterns.'
    ],
    'Interpretation': [
        'Compare with SHAP results.',
        'Compare with SHAP results.',
        'Compare with SHAP results.',
        'Compare with SHAP results.',
        'Compare with SHAP results.'
    ]
})

st.dataframe(domain_comparison, use_container_width=True)

st.caption(
    'These are domain-informed hypotheses, not guaranteed relationships. '
    'Actual effects should be checked against the model explanations.'
)

st.divider()

st.subheader('4. Bias and Limitations')

st.markdown("""
- **Historical Bias:** The model learns from historical booking data,
  which may contain past patterns and biases.
- **Data Limitations:** Missing or inaccurate booking information
  can affect prediction quality.
- **Model Limitations:** Predictions are estimates, not guaranteed outcomes.
- **SHAP Limitations:** SHAP explains model behavior, not real-world causation.
- **Fairness:** Model performance may differ across hotel or customer groups.
- **Human Review:** Staff should review flagged bookings instead of
  automatically canceling reservations.
""")

st.warning(
    'The model is a decision-support tool and should not be used '
    'as the only basis for booking cancellation decisions.'
)
        'Decision support only: never cancel a reservation automatically '
        'based on a model score or explanation.'
    )
