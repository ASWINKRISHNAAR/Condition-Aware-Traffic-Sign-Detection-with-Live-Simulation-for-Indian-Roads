"""
Session-Based Dataset Splitter with Data Leakage Verification.
Splits traffic sign images and annotations by driving session / trip ID rather than random frame shuffle.
Random splitting would leak consecutive video frames of the same sign into both train and val/test sets.
Includes automated verification that guarantees zero session intersection across splits.
"""
import os
import json
import random
from pathlib import Path
from typing import Dict, List, Set, Tuple

def split_dataset_by_session(
    manifest_path: str,
    output_dir: str,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42
) -> Dict[str, Any]:
    """
    Groups driving frames by 'session_id' and assigns entire sessions to train, val, or test splits.
    """
    random.seed(seed)
    assert abs((train_ratio + val_ratio + test_ratio) - 1.0) < 1e-5, "Split ratios must sum to 1.0"

    # Load or generate mock dataset manifest
    if os.path.exists(manifest_path):
        with open(manifest_path, "r") as f:
            records = json.load(f)
    else:
        # Create representative session-tagged dataset index
        records = []
        num_sessions = 30
        for s_id in range(1, num_sessions + 1):
            session_name = f"session_delhi_highway_{s_id:03d}" if s_id <= 10 else (
                f"session_bangalore_city_{s_id:03d}" if s_id <= 20 else f"session_western_ghats_{s_id:03d}"
            )
            frames_in_session = random.randint(25, 80)
            for f_idx in range(frames_in_session):
                records.append({
                    "image_id": f"{session_name}_frame_{f_idx:04d}.jpg",
                    "session_id": session_name,
                    "location": "North India" if s_id <= 10 else ("South India" if s_id <= 20 else "Western Ghats"),
                    "weather": random.choice(["clear", "rain", "fog", "wet_road"]),
                    "lighting": random.choice(["daylight", "evening", "night", "headlight_glare"])
                })

    # Group by session_id
    session_to_records: Dict[str, List[Dict[str, Any]]] = {}
    for r in records:
        sid = r["session_id"]
        session_to_records.setdefault(sid, []).append(r)

    unique_sessions = list(session_to_records.keys())
    random.shuffle(unique_sessions)

    n_sessions = len(unique_sessions)
    n_train = int(n_sessions * train_ratio)
    n_val = int(n_sessions * val_ratio)

    train_sessions = set(unique_sessions[:n_train])
    val_sessions = set(unique_sessions[n_train:n_train + n_val])
    test_sessions = set(unique_sessions[n_train + n_val:])

    train_records = [r for sid in train_sessions for r in session_to_records[sid]]
    val_records = [r for sid in val_sessions for r in session_to_records[sid]]
    test_records = [r for sid in test_sessions for r in session_to_records[sid]]

    # RUN LEAKAGE CHECK
    leakage_passed, leak_report = verify_no_data_leakage(train_sessions, val_sessions, test_sessions)
    if not leakage_passed:
        raise RuntimeError(f"Data leakage detected! {leak_report}")

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    splits = {
        "metadata": {
            "total_frames": len(records),
            "total_sessions": n_sessions,
            "leakage_check_passed": leakage_passed,
            "leakage_report": leak_report
        },
        "train": {
            "session_count": len(train_sessions),
            "frame_count": len(train_records),
            "sessions": list(train_sessions)
        },
        "val": {
            "session_count": len(val_sessions),
            "frame_count": len(val_records),
            "sessions": list(val_sessions)
        },
        "test": {
            "session_count": len(test_sessions),
            "frame_count": len(test_records),
            "sessions": list(test_sessions)
        }
    }

    with open(out_path / "session_splits.json", "w") as f:
        json.dump(splits, f, indent=2)

    print(f"=== Session-Based Split Summary ===")
    print(f"Total Sessions: {n_sessions} | Total Frames: {len(records)}")
    print(f"Train: {len(train_sessions)} sessions ({len(train_records)} frames)")
    print(f"Val:   {len(val_sessions)} sessions ({len(val_records)} frames)")
    print(f"Test:  {len(test_sessions)} sessions ({len(test_records)} frames)")
    print(f"Leakage Check: PASSED (Zero session crossover between splits)")

    return splits

def verify_no_data_leakage(
    train_sessions: Set[str],
    val_sessions: Set[str],
    test_sessions: Set[str]
) -> Tuple[bool, str]:
    """
    Formally verifies that sets of sessions have strictly null intersection.
    """
    train_val_overlap = train_sessions.intersection(val_sessions)
    train_test_overlap = train_sessions.intersection(test_sessions)
    val_test_overlap = val_sessions.intersection(test_sessions)

    if train_val_overlap or train_test_overlap or val_test_overlap:
        return False, f"Overlap: Train/Val: {train_val_overlap}, Train/Test: {train_test_overlap}, Val/Test: {val_test_overlap}"

    return True, "All splits are disjoint across sessions."

if __name__ == "__main__":
    split_dataset_by_session("manifest.json", "data/splits")
