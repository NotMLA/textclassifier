"""
Advanced model performance metrics and bias analysis
"""
import numpy as np
from sklearn.metrics import (
    precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, roc_curve, auc
)


def compute_performance_metrics(y_true, y_pred, y_proba):
    """
    Compute comprehensive performance metrics
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        y_proba: Prediction probabilities
    
    Returns:
        Dictionary with all metrics
    """
    # Ensure numeric format
    y_true = np.array([1 if str(x).lower() in {"1", "true", "suitable"} else 0 for x in y_true])
    y_pred = np.array([1 if str(x).lower() in {"1", "true", "suitable"} else 0 for x in y_pred])
    y_proba = np.array(y_proba)
    
    # Handle edge cases
    if len(np.unique(y_true)) < 2:
        return {
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "auc_roc": 0.0,
            "accuracy": float(np.mean(y_true == y_pred)),
            "tn": 0, "fp": 0, "fn": 0, "tp": 0,
        }
    
    try:
        auc_roc = roc_auc_score(y_true, y_proba)
    except:
        auc_roc = 0.0
    
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    
    return {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "auc_roc": float(auc_roc),
        "accuracy": float(np.mean(y_true == y_pred)),
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
    }


def compute_roc_curve_data(y_true, y_proba):
    """Generate ROC curve data for visualization"""
    y_true = np.array([1 if str(x).lower() in {"1", "true", "suitable"} else 0 for x in y_true])
    y_proba = np.array(y_proba)
    
    if len(np.unique(y_true)) < 2:
        return None
    
    try:
        fpr, tpr, _ = roc_curve(y_true, y_proba)
        roc_auc = auc(fpr, tpr)
        return {
            "fpr": fpr.tolist(),
            "tpr": tpr.tolist(),
            "auc": float(roc_auc)
        }
    except:
        return None


def compute_disparate_impact_ratio(selected_by_group):
    """
    Calculate disparate impact ratio
    Selection rate for protected group / Selection rate for non-protected group
    Ratio < 0.8 indicates potential disparate impact (80% rule)
    """
    if not selected_by_group or len(selected_by_group) < 2:
        return {}
    
    ratios = {}
    groups = list(selected_by_group.keys())
    
    for i, group1 in enumerate(groups):
        for group2 in groups[i+1:]:
            rate1 = selected_by_group[group1]["rate"]
            rate2 = selected_by_group[group2]["rate"]
            
            if rate2 > 0:
                ratio = rate1 / rate2
                label = f"{group1}_vs_{group2}"
                ratios[label] = {
                    "ratio": float(ratio),
                    "adverse_impact": ratio < 0.8 if rate1 < rate2 else ratio > 1.25,
                    "rate1": float(rate1),
                    "rate2": float(rate2),
                }
    
    return ratios


def compute_demographic_parity(history):
    """
    Compute fairness metrics per demographic group
    Returns selection rates and disparities
    """
    selected_by_group = {}
    
    for gender in ["female", "male", "unknown"]:
        records = [h for h in history if h.get("gender", "unknown").lower() == gender.lower()]
        if not records:
            continue
        
        selected = sum(1 for h in records if h.get("prediction_label") == "Suitable")
        rate = selected / len(records) if len(records) > 0 else 0
        
        selected_by_group[gender] = {
            "total": len(records),
            "selected": selected,
            "rate": float(rate),
        }
    
    disparate_impact = compute_disparate_impact_ratio(selected_by_group)
    
    return {
        "by_group": selected_by_group,
        "disparate_impact": disparate_impact,
    }


def get_debiasing_recommendations(history, metrics):
    """
    Generate interactive debiasing recommendations
    """
    recommendations = []
    
    # Check for gender bias
    parity = compute_demographic_parity(history)
    by_group = parity["by_group"]
    
    if len(by_group) >= 2:
        for gender, data in by_group.items():
            if data["rate"] < 0.5:
                recommendations.append({
                    "type": "low_selection_rate",
                    "severity": "high" if data["rate"] < 0.3 else "medium",
                    "gender": gender,
                    "rate": round(data["rate"] * 100, 1),
                    "message": f"Only {round(data['rate']*100, 1)}% of {gender} candidates selected. Review selection criteria.",
                    "action": "Review keywords/criteria that may disadvantage this group"
                })
    
    # Check disparate impact
    for label, di in parity["disparate_impact"].items():
        if di["adverse_impact"]:
            recommendations.append({
                "type": "disparate_impact",
                "severity": "critical" if di["ratio"] < 0.6 else "high",
                "comparison": label,
                "ratio": round(di["ratio"], 3),
                "message": f"Disparate impact detected (ratio: {round(di['ratio'], 3)}). The 80% rule may be violated.",
                "action": "Audit selection criteria and retrain with balanced data"
            })
    
    # Check model confidence
    if history:
        avg_conf = sum(h.get("confidence", 0) for h in history) / len(history)
        if avg_conf > 0.9:
            recommendations.append({
                "type": "overconfidence",
                "severity": "medium",
                "confidence": round(avg_conf, 3),
                "message": f"Model is highly confident ({round(avg_conf*100, 1)}%). Risk of not catching edge cases.",
                "action": "Review edge cases and lower confidence threshold"
            })
        elif avg_conf < 0.6:
            recommendations.append({
                "type": "low_confidence",
                "severity": "medium",
                "confidence": round(avg_conf, 3),
                "message": f"Model confidence is low ({round(avg_conf*100, 1)}%). May need more training data.",
                "action": "Collect more training data or adjust features"
            })
    
    # Check data diversity
    if by_group:
        max_rate = max(d["rate"] for d in by_group.values())
        min_rate = min(d["rate"] for d in by_group.values())
        if (max_rate - min_rate) > 0.3:
            recommendations.append({
                "type": "bias_variance",
                "severity": "high",
                "variance": round(max_rate - min_rate, 3),
                "message": f"Large difference in selection rates across groups ({round(max_rate-min_rate, 1)}*100%).",
                "action": "Check for hidden protected attributes or correlated features"
            })
    
    return sorted(recommendations, key=lambda x: {"critical": 0, "high": 1, "medium": 2}[x["severity"]])
