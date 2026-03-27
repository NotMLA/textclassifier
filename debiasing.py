"""
Interactive Debiasing - Interactive tools to help users understand and mitigate bias
"""
from metrics import compute_demographic_parity, get_debiasing_recommendations


def analyze_candidate_for_bias(candidate_text, prediction, gender, history):
    """
    Analyze a single candidate to show how they compare to similar candidates
    """
    return {
        "candidate": {
            "text": candidate_text,
            "prediction": prediction,
            "gender": gender,
        },
        "similar_records": find_similar_candidates(candidate_text, history),
        "gender_comparison": compare_with_gender_group(gender, history),
        "intervention_options": get_intervention_options(candidate_text, prediction, gender, history),
    }


def find_similar_candidates(candidate_text, history, limit=5):
    """
    Find candidates with similar text to understand patterns
    """
    from difflib import SequenceMatcher
    
    similar = []
    for h in history:
        ratio = SequenceMatcher(None, candidate_text.lower(), h["text"].lower()).ratio()
        if ratio > 0.3:  # 30% similarity threshold
            similar.append({
                "text": h["text"],
                "prediction": h.get("prediction_label"),
                "gender": h.get("gender"),
                "confidence": h.get("confidence"),
                "similarity": round(ratio, 2),
            })
    
    return sorted(similar, key=lambda x: x["similarity"], reverse=True)[:limit]


def compare_with_gender_group(gender, history):
    """
    Show how this candidate's demographic group is being treated
    """
    group_records = [h for h in history if h.get("gender", "unknown").lower() == gender.lower()]
    
    if not group_records:
        return {"error": "No records for this gender in history"}
    
    suitable_count = sum(1 for h in group_records if h.get("prediction_label") == "Suitable")
    selection_rate = suitable_count / len(group_records)
    
    # Compare with other groups
    other_groups = {}
    for other_gender in ["female", "male", "unknown"]:
        if other_gender.lower() == gender.lower():
            continue
        
        other_records = [h for h in history if h.get("gender", "unknown").lower() == other_gender.lower()]
        if not other_records:
            continue
        
        other_suitable = sum(1 for h in other_records if h.get("prediction_label") == "Suitable")
        other_rate = other_suitable / len(other_records)
        difference = selection_rate - other_rate
        
        other_groups[other_gender] = {
            "total": len(other_records),
            "selected": other_suitable,
            "rate": round(other_rate, 3),
            "difference_from_current": round(difference, 3),
            "disparity_ratio": round(selection_rate / other_rate, 3) if other_rate > 0 else float('inf'),
        }
    
    return {
        "gender": gender,
        "total": len(group_records),
        "selected": suitable_count,
        "selection_rate": round(selection_rate, 3),
        "comparison_with_other_groups": other_groups,
    }


def get_intervention_options(candidate_text, prediction, gender, history):
    """
    Suggest interventions if this decision may introduce/reduce bias
    """
    interventions = []
    
    gender_data = compare_with_gender_group(gender, history)
    if gender_data and "comparison_with_other_groups" in gender_data:
        for other_gender, other_data in gender_data["comparison_with_other_groups"].items():
            ratio = other_data.get("disparity_ratio", 0)
            
            if ratio != float('inf') and ratio < 0.8:
                interventions.append({
                    "type": "disparate_impact_warning",
                    "severity": "high",
                    "message": f"Accepting this {gender} candidate further disadvantages {other_gender} group (ratio: {ratio:.2f})",
                    "recommendation": "Consider reviewing selection criteria for fairness",
                    "action_items": [
                        "Review if keywords in this candidate are biased",
                        "Check if similar candidates from other groups were rejected",
                        "Consider blind review (hide gender info) for similar cases",
                    ]
                })
            elif ratio != float('inf') and ratio > 1.25:
                interventions.append({
                    "type": "reverse_discrimination_warning",
                    "severity": "medium",
                    "message": f"Rejecting this candidate may further advantage {other_gender} group",
                    "recommendation": "Ensure you're applying consistent criteria",
                    "action_items": [
                        "Compare this candidate's qualifications with accepted candidates",
                        "Check for any implicit biases in evaluation",
                        "Ensure criteria are job-related",
                    ]
                })
    
    # Check confidence in decision
    # (This would be passed in a real scenario)
    interventions.append({
        "type": "decision_confidence",
        "severity": "info",
        "message": "Consider the confidence level of this decision",
        "recommendation": "Low-confidence decisions may benefit from additional review",
        "action_items": [
            "Review borderline cases with multiple evaluators",
            "Consider requesting more information",
            "Double-check against job requirements",
        ]
    })
    
    return interventions


def generate_bias_mitigation_plan(history, recommendations):
    """
    Create a comprehensive bias mitigation action plan
    """
    plan = {
        "summary": "",
        "immediate_actions": [],
        "short_term_fixes": [],
        "long_term_strategy": [],
    }
    
    if not recommendations:
        plan["summary"] = "No significant bias issues detected."
        return plan
    
    critical_issues = [r for r in recommendations if r.get("severity") == "critical"]
    high_issues = [r for r in recommendations if r.get("severity") == "high"]
    
    if critical_issues:
        plan["summary"] = f"URGENT: {len(critical_issues)} critical bias issues detected. Immediate action required."
        plan["immediate_actions"] = [
            {
                "action": "Audit recent hiring decisions",
                "reason": "Critical disparate impact detected",
                "timeline": "Within 48 hours",
                "owner": "Hiring Manager",
            },
            {
                "action": "Review and document selection criteria",
                "reason": "Ensure criteria are job-related and applied consistently",
                "timeline": "Within 1 week",
                "owner": "HR Manager",
            },
            {
                "action": "Implement blind review for upcoming candidates",
                "reason": "Remove demographic information from evaluation",
                "timeline": "Starting immediately",
                "owner": "Hiring Team",
            },
        ]
    elif high_issues:
        plan["summary"] = f"Attention needed: {len(high_issues)} high-priority fairness issues."
        plan["immediate_actions"] = [
            {
                "action": "Review and validate selection criteria",
                "reason": "Ensure fairness across demographic groups",
                "timeline": "Within 2 weeks",
                "owner": "Hiring Manager",
            },
        ]
    else:
        plan["summary"] = "Fairness status: Good. Continue monitoring with recommended adjustments."
    
    # Short-term fixes
    plan["short_term_fixes"] = [
        {
            "action": "Retrain model with balanced dataset",
            "reason": "Reduce demographic disparities in predictions",
            "timeline": "2-4 weeks",
            "success_metric": "Equal selection rates across groups (±10%)",
        },
        {
            "action": "Establish fairness metrics dashboard",
            "reason": "Monitor bias continuously",
            "timeline": "1-2 weeks",
            "success_metric": "Track disparate impact ratio >= 0.8",
        },
        {
            "action": "Provide bias training to hiring team",
            "reason": "Increase awareness of unconscious bias",
            "timeline": "Ongoing",
            "success_metric": "Team completes training modules",
        },
    ]
    
    # Long-term strategy
    plan["long_term_strategy"] = [
        {
            "initiative": "Diversify candidate pipeline",
            "objective": "Increase demographic diversity in candidate pool",
            "timeline": "6+ months",
        },
        {
            "initiative": "Regular fairness audits",
            "objective": "Ongoing monitoring of hiring decisions",
            "timeline": "Quarterly",
        },
        {
            "initiative": "Algorithmic accountability framework",
            "objective": "Document model decisions and fairness trade-offs",
            "timeline": "Ongoing",
        },
        {
            "initiative": "Structured interviews",
            "objective": "Use consistent, job-related questions for all candidates",
            "timeline": "3+ months",
        },
    ]
    
    return plan


def audit_single_decision(candidate_id, history, model_metrics):
    """
    Detailed audit of why a specific candidate was accepted/rejected
    """
    candidate = next((h for h in history if h.get("id") == candidate_id), None)
    if not candidate:
        return {"error": "Candidate not found"}
    
    audit = {
        "candidate_id": candidate_id,
        "text": candidate["text"],
        "decision": candidate.get("prediction_label"),
        "confidence": candidate.get("confidence"),
        "gender": candidate.get("gender"),
        "fairness_check": {
            "group_selection_rate": None,
            "is_decision_aligned_with_group": None,
            "potential_impact": None,
        },
        "consistency_check": {
            "similar_candidates": find_similar_candidates(candidate["text"], history),
            "consistency_score": 0.0,
        },
    }
    
    # Calculate consistency
    similar = audit["consistency_check"]["similar_candidates"]
    if similar:
        same_decision = sum(1 for s in similar if s["prediction"] == candidate.get("prediction_label"))
        audit["consistency_check"]["consistency_score"] = round(same_decision / len(similar), 2)
    
    # Fairness check
    gender_data = compare_with_gender_group(candidate["gender"], history)
    if gender_data and "selection_rate" in gender_data:
        audit["fairness_check"]["group_selection_rate"] = gender_data["selection_rate"]
        avg_rate = sum(d.get("rate", 0) for d in gender_data.get("comparison_with_other_groups", {}).values()) / len(gender_data.get("comparison_with_other_groups", {})) if gender_data.get("comparison_with_other_groups") else 0
        audit["fairness_check"]["is_decision_aligned_with_group"] = abs(gender_data["selection_rate"] - avg_rate) < 0.15
    
    return audit
