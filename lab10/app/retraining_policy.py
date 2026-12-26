ACCURACY_DROP_THRESHOLD = 0.05
CONSECUTIVE_DRIFT_DAYS = 3


def evaluate_retraining_policy(
    drift_days=0,
    baseline_accuracy=None,
    current_accuracy=None,
):
    """
    Decide whether model retraining or investigation is needed.
    """

    reasons = []

    if drift_days >= CONSECUTIVE_DRIFT_DAYS:
        reasons.append(
            "Drift detected for 3 or more consecutive days."
        )

    if (
        baseline_accuracy is not None
        and current_accuracy is not None
    ):
        accuracy_drop = baseline_accuracy - current_accuracy

        if accuracy_drop > ACCURACY_DROP_THRESHOLD:
            reasons.append(
                "Validation accuracy dropped by more than 5 percentage points."
            )

    return {
        "retraining_investigation_required": len(reasons) > 0,
        "reasons": reasons,
    }