"""
Comprehensive End-to-End API and Pipeline Integration Tests.
"""
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def test_health_endpoint():
    res = client.get("/api/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "healthy"
    assert "device" in data
    assert "active_variant" in data

def test_classes_endpoint():
    res = client.get("/api/classes")
    assert res.status_code == 200
    data = res.json()
    assert data["total_classes"] == 30
    assert data["priority_classes_count"] == 8
    priority_names = [c["name"] for c in data["priority_classes"]]
    assert "Stop" in priority_names
    assert "Give Way" in priority_names
    assert "No Entry" in priority_names
    assert "Speed Limit 50" in priority_names
    assert "Pedestrian Crossing" in priority_names
    assert "School Ahead" in priority_names
    assert "Speed Breaker" in priority_names
    assert "Hairpin Bend" in priority_names

def test_conditions_endpoint():
    res = client.get("/api/conditions")
    assert res.status_code == 200
    data = res.json()
    assert len(data["lighting_conditions"]) >= 6
    assert len(data["weather_conditions"]) >= 4

def test_presets_and_detection():
    # Test presets
    p_res = client.get("/api/detect/presets")
    assert p_res.status_code == 200
    presets = p_res.json()
    assert len(presets) >= 4

    # Test load preset
    load_res = client.get(f"/api/detect/preset/{presets[0]['id']}")
    assert load_res.status_code == 200
    p_data = load_res.json()
    assert "image_b64" in p_data
    assert "detections" in p_data
    assert "condition" in p_data
    assert "fps" in p_data

def test_simulation_generate():
    payload = {
        "road_type": "mountain_ghat",
        "lighting": "daylight",
        "weather": "fog",
        "num_signs": 2,
        "seed": 42,
        "model_variant": "v7_video_voting"
    }
    res = client.post("/api/simulate/generate", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert "image_b64" in data
    assert len(data["ground_truth"]) == 2
    assert "hit_miss_analysis" in data
    assert "summary" in data
    assert "fps" in data

def test_simulation_stress_sweep():
    payload = {
        "model_variant": "v7_video_voting"
    }
    res = client.post("/api/simulate/stress-sweep", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert data["total_conditions_tested"] >= 6
    assert "condition_results" in data
    assert "class_breakdown" in data
    assert data["overall_recall"] > 0.0

def test_video_stream_simulation():
    res = client.post("/api/detect/video-simulation?num_frames=10&enable_voting=true")
    assert res.status_code == 200
    data = res.json()
    assert data["total_frames"] == 10
    assert len(data["frames"]) == 10
    assert "total_flickers_suppressed" in data

def test_ablation_benchmark():
    res = client.get("/api/benchmark/ablation")
    assert res.status_code == 200
    data = res.json()
    assert len(data["variants"]) >= 7
    assert len(data["priority_classes"]) == 8
    assert "key_takeaways" in data

if __name__ == "__main__":
    pytest.main(["-v", __file__])
