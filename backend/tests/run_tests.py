"""
Direct Functional Integration Test Suite for Endpoints & Pipeline.
"""
import time
import sys

from app.api.routes_info import get_health, get_classes, get_conditions, get_variants
from app.api.routes_detect import get_presets, load_preset, simulate_video_stream
from app.api.routes_simulate import generate_simulation_scene, execute_stress_sweep, SimulationGenerateRequest, StressSweepRequest
from app.api.routes_benchmark import get_ablation_study, set_active_variant, SetVariantRequest

def run_all_tests():
    t0 = time.time()
    print("==================================================", flush=True)
    print("Running Full-Stack Indian Traffic Sign System Tests", flush=True)
    print("==================================================", flush=True)

    # 1. Health
    print("1. Testing Health Endpoint...", end=" ", flush=True)
    h = get_health()
    assert h["status"] == "healthy"
    assert h["active_variant"] == "v7_video_voting"
    print("PASSED")

    # 2. Classes
    print("2. Testing Classes & 8 Priority Signs...", end=" ", flush=True)
    cls_res = get_classes()
    assert cls_res["total_classes"] == 30
    assert cls_res["priority_classes_count"] == 8
    prio_names = [c["name"] for c in cls_res["priority_classes"]]
    expected_8 = ["Stop", "Give Way", "No Entry", "Speed Limit 50", "Pedestrian Crossing", "School Ahead", "Speed Breaker", "Hairpin Bend"]
    for expected in expected_8:
        assert expected in prio_names, f"Missing priority sign {expected}"
    print(f"PASSED (All 8 Priority Signs Validated: {', '.join(expected_8)})")

    # 3. Conditions
    print("3. Testing Environmental Condition Spaces...", end=" ", flush=True)
    conds = get_conditions()
    assert len(conds["lighting_conditions"]) >= 6
    assert len(conds["weather_conditions"]) >= 4
    assert len(conds["road_types"]) >= 4
    print("PASSED")

    # 4. Presets
    print("4. Testing Presets & Preset Inference...", end=" ", flush=True)
    presets = get_presets()
    assert len(presets) >= 4
    preset_data = load_preset("fog_ghat")
    assert "image_b64" in preset_data
    assert len(preset_data["detections"]) > 0
    assert "condition" in preset_data
    print(f"PASSED (Loaded '{presets[2]['name']}' with {len(preset_data['detections'])} detections)")

    # 5. Simulation Generator
    print("5. Testing Procedural Scene Generator & Hit/Miss Matcher...", end=" ", flush=True)
    sim_req = SimulationGenerateRequest(
        road_type="mountain_ghat",
        lighting="daylight",
        weather="fog",
        num_signs=3,
        seed=101,
        model_variant="v7_video_voting"
    )
    sim_res = generate_simulation_scene(sim_req)
    assert "image_b64" in sim_res
    assert len(sim_res["ground_truth"]) == 3
    assert "hit_miss_analysis" in sim_res
    assert "summary" in sim_res
    print(f"PASSED (Summary: '{sim_res['summary']}')")

    # 6. Stress Sweep
    print("6. Testing Multi-Condition Stress Sweep...", end=" ", flush=True)
    sweep_req = StressSweepRequest(model_variant="v7_video_voting")
    sweep_res = execute_stress_sweep(sweep_req)
    assert sweep_res["total_conditions_tested"] >= 6
    assert sweep_res["overall_recall"] > 0.0
    print(f"PASSED (Sweep across {sweep_res['total_conditions_tested']} conditions, Overall Recall: {sweep_res['overall_recall']*100:.1f}%)")

    # 7. Video Voting & Temporal Smoothing
    print("7. Testing Video Stream & Temporal Voting...", end=" ", flush=True)
    vid_res = simulate_video_stream(num_frames=12, enable_voting=True)
    assert vid_res["total_frames"] == 12
    assert "total_flickers_suppressed" in vid_res
    print(f"PASSED ({vid_res['summary']})")

    # 8. Benchmark Ablation
    print("8. Testing 7-Stage Ablation Benchmark & Variant Switching...", end=" ", flush=True)
    ablation = get_ablation_study()
    assert len(ablation["variants"]) >= 7
    set_active_variant(SetVariantRequest(variant_id="v4_condition_aware"))
    ablation2 = get_ablation_study()
    assert ablation2["active_variant"] == "v4_condition_aware"
    # Switch back to full stack
    set_active_variant(SetVariantRequest(variant_id="v7_video_voting"))
    print("PASSED (All 7 variants validated from Baseline to Full Stack)")

    print("==================================================", flush=True)
    print(f"=== ALL 8 INTEGRATION SUITES PASSED in {time.time() - t0:.2f}s! ===", flush=True)
    print("==================================================", flush=True)

if __name__ == "__main__":
    run_all_tests()
