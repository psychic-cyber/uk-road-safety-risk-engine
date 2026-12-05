"""Filtered descriptive STATS19 collision insights for the research dashboard."""

from flask import Blueprint, jsonify, request
import pandas as pd

FILTERS = (
    'speed_limit', 'road_type', 'light_conditions',
    'weather_conditions', 'urban_or_rural_area',
)


def create_insights_blueprint(dataset: pd.DataFrame) -> Blueprint:
    """Create routes backed by the processed collision dataset, without model retraining."""
    blueprint = Blueprint('road_safety_insights', __name__)
    frame = dataset.copy()
    # Preserve unknown categories distinctly, including original missing codes.
    for key in FILTERS:
        frame[key] = pd.to_numeric(frame[key], errors='coerce').fillna(-1).astype(int)
    options = {key: sorted(frame[key].unique().tolist()) for key in FILTERS}

    @blueprint.get('/api/insights')
    def insights():
        unexpected = set(request.args) - set(FILTERS)
        if unexpected:
            return jsonify(error='Unknown filter: ' + ', '.join(sorted(unexpected))), 400
        selected = frame
        for key in FILTERS:
            value = request.args.get(key)
            if value is None or value == '':
                continue
            try:
                number = int(value)
            except ValueError:
                return jsonify(error=f'{key} must be an integer category code'), 400
            if number not in options[key]:
                return jsonify(error=f'Unsupported {key} category'), 400
            selected = selected.loc[selected[key] == number]

        total = len(selected)
        high = int(selected['binary_high_risk'].sum())

        def group(key):
            grouped = (selected.groupby(key, dropna=False)['binary_high_risk']
                       .agg(total='count', high_risk='sum').reset_index())
            output = []
            for record in grouped.to_dict('records'):
                n = int(record['total'])
                h = int(record['high_risk'])
                output.append({
                    'value': int(record[key]), 'total': n,
                    'high_risk': h, 'slight': n - h,
                    'high_risk_pct': round(100 * h / n, 2) if n else 0,
                })
            return output

        groups = {key: group(key) for key in
                  ('speed_limit', 'light_conditions', 'urban_or_rural_area')}
        findings = []
        if not total:
            findings.append('No recorded collisions match these filters. Try a broader selection.')
        else:
            findings.append(f'{high:,} of {total:,} matching recorded collisions were Fatal/Serious ({100 * high / total:.2f}%).')
            for key, label in (('speed_limit', 'speed-limit'),
                               ('light_conditions', 'lighting'),
                               ('urban_or_rural_area', 'area')):
                eligible = [r for r in groups[key] if r['total'] >= 30]
                if eligible:
                    highest = max(eligible, key=lambda r: r['high_risk_pct'])
                    findings.append(
                        f'Among {label} groups with at least 30 records, code {highest["value"]} '
                        f'has the highest observed high-severity share: '
                        f'{highest["high_risk_pct"]:.2f}% ({highest["high_risk"]:,}/{highest["total"]:,}).'
                    )
        return jsonify({
            'summary': {'total': total, 'high_risk': high, 'slight': total - high,
                        'high_risk_pct': round(100 * high / total, 2) if total else 0},
            'groups': groups, 'options': options, 'findings': findings,
            'note': 'Descriptive severity proportions conditional on a recorded collision; not causal or exposure adjusted.',
        })

    return blueprint
