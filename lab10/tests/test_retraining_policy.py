from app.retraining_policy import evaluate_retraining_policy


def test_no_retraining_needed():
    result = evaluate_retraining_policy(
        drift_days=1,
        baseline_accuracy=0.92,
        current_accuracy=0.91,
    )

    assert result["retraining_investigation_required"] is False


def test_three_consecutive_drift_days_trigger_investigation():
    result = evaluate_retraining_policy(
        drift_days=3,
    )

    assert result["retraining_investigation_required"] is True


def test_accuracy_drop_triggers_investigation():
    result = evaluate_retraining_policy(
        baseline_accuracy=0.92,
        current_accuracy=0.85,
    )

    assert result["retraining_investigation_required"] is True


def test_both_conditions_can_trigger_investigation():
    result = evaluate_retraining_policy(
        drift_days=3,
        baseline_accuracy=0.92,
        current_accuracy=0.85,
    )

    assert result["retraining_investigation_required"] is True
    assert len(result["reasons"]) == 2

def test_deliberate_ci_failure():
    assert 1 == 2