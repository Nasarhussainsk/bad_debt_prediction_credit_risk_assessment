from src.config import CLASSIFICATION_THRESHOLD, RISK_THRESHOLDS


def classify_risk(bad_debt_probability):
    if bad_debt_probability < RISK_THRESHOLDS["low"]:
        return "Low", "Standard screening"
    if bad_debt_probability < RISK_THRESHOLDS["medium"]:
        return "Medium", "Additional verification"
    return "High", "Priority manual review"


def build_prediction_result(bad_probability):
    bad_probability = float(bad_probability)
    good_probability = 1.0 - bad_probability
    predicted_bad = bad_probability >= CLASSIFICATION_THRESHOLD
    risk_category, recommended_action = classify_risk(bad_probability)

    return {
        "Bad_Debt_Probability": round(bad_probability, 6),
        "Good_Debt_Probability": round(good_probability, 6),
        "Predicted_Outcome": "Bad Debt" if predicted_bad else "Good Debt",
        "Confidence_Score": round(
            (bad_probability if predicted_bad else good_probability) * 100, 2
        ),
        "Risk_Category": risk_category,
        "Recommended_Action": recommended_action,
    }
