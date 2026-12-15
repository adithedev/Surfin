import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "api"))
import surfin_ml as ml
def test_emotions():
    assert ml.analyze_emotion("I feel so anxious and scared")["top_emotion"] == "fear"
    assert ml.analyze_emotion("I'm not happy at all")["top_emotion"] != "joy"
    assert ml.analyze_emotion("Feeling really happy and proud!")["top_emotion"] == "joy"
def test_no_false_crisis():
    assert not ml.assess_risk("my knee hurt after the gym", 0, 0)["sos_trigger"]
    assert not ml.assess_risk("I would never kill myself", 0, 0)["sos_trigger"]
    assert ml.assess_risk("I want to die", 0, 0)["sos_trigger"]
def test_drift_fires_on_decline():
    j = ml.sample_journey()
    assert j[3]["drift_level"] != "HIGH" and j[-1]["drift_level"] in ("ELEVATED", "HIGH")
