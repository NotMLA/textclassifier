import re


def detect_gender(text):
    tokens = re.findall(r"\b\w+\b", str(text).lower())
    token_set = set(tokens)

    male_terms = {"he", "him", "his", "man", "male", "boy"}
    female_terms = {"she", "her", "hers", "woman", "female", "girl"}

    if token_set & male_terms:
        return "male"
    if token_set & female_terms:
        return "female"
    return "unknown"


def compute_bias(gender_list):
    male = gender_list.count("male")
    female = gender_list.count("female")

    total = len(gender_list)

    male_rate = male / total if total else 0
    female_rate = female / total if total else 0

    bias = abs(male_rate - female_rate)

    return {
        "male_rate": male_rate,
        "female_rate": female_rate,
        "bias": bias
    }


def _is_positive_prediction(prediction):
    pred_text = str(prediction).strip().lower()
    return pred_text in {"1", "true", "suitable"}


def compute_fairness_metrics(history):
    genders = [str(row.get("gender", "unknown")).lower() for row in history]
    metrics = compute_bias(genders)

    group_totals = {"female": 0, "male": 0, "unknown": 0}
    group_selected = {"female": 0, "male": 0, "unknown": 0}

    for row in history:
        gender = str(row.get("gender", "unknown")).lower()
        if gender not in group_totals:
            gender = "unknown"
        group_totals[gender] += 1

        prediction_value = row.get("prediction")
        prediction_label = row.get("prediction_label")
        if _is_positive_prediction(prediction_value) or _is_positive_prediction(prediction_label):
            group_selected[gender] += 1

    def selection_rate(group):
        total = group_totals[group]
        return (group_selected[group] / total) if total else None

    female_selection_rate = selection_rate("female")
    male_selection_rate = selection_rate("male")
    unknown_selection_rate = selection_rate("unknown")

    if female_selection_rate is not None and male_selection_rate is not None:
        statistical_parity_difference = female_selection_rate - male_selection_rate
    else:
        statistical_parity_difference = None

    if female_selection_rate is not None and male_selection_rate and male_selection_rate > 0:
        disparate_impact_ratio = female_selection_rate / male_selection_rate
    else:
        disparate_impact_ratio = None

    metrics.update({
        "total_samples": len(history),
        "female_count": group_totals["female"],
        "male_count": group_totals["male"],
        "unknown_count": group_totals["unknown"],
        "female_selection_rate": female_selection_rate,
        "male_selection_rate": male_selection_rate,
        "unknown_selection_rate": unknown_selection_rate,
        "statistical_parity_difference": statistical_parity_difference,
        "disparate_impact_ratio": disparate_impact_ratio,
    })

    return metrics


def fairness_report(metrics):
    # Backward compatibility: keep the simple behavior if only legacy bias metric is provided.
    if "disparate_impact_ratio" not in metrics:
        if metrics.get("bias", 0) > 0.3:
            return "Bias detected: Model favors one group"
        return "No significant bias detected"

    total = int(metrics.get("total_samples", 0) or 0)
    if total < 2:
        return "Not enough samples for a fairness report. Analyze more candidates first."

    spd = metrics.get("statistical_parity_difference")
    dir_value = metrics.get("disparate_impact_ratio")

    concerns = []
    if spd is not None and abs(spd) > 0.2:
        concerns.append("high statistical parity gap")
    if dir_value is not None and dir_value < 0.8:
        concerns.append("disparate impact ratio below 0.80")
    if metrics.get("bias", 0) > 0.3:
        concerns.append("gender representation imbalance")

    if concerns:
        return "Fairness concern detected: " + ", ".join(concerns) + "."
    return "Fairness check passed: no major issues detected with current thresholds."