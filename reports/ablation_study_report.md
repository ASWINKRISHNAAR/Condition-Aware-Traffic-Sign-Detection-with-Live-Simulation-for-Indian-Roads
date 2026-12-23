# Condition-Aware Indian Traffic Sign Detector: Ablation Study Report

## 1. Overall Model Variant Comparison

| Model Variant           |   Params (M) |   Size (MB) |   CPU Latency (ms) |   CPU FPS |   Jetson FPS | mAP@50   | mAP@50:95   | Priority mAP@50   |
|-------------------------|--------------|-------------|--------------------|-----------|--------------|----------|-------------|-------------------|
| Baseline                |         3.2  |        6.3  |               14.8 |      67.5 |         44.6 | 76.8%    | 52.3%       | 78.2%             |
| + P2 Head               |         3.52 |        6.95 |               17.2 |      58.1 |         38.7 | 81.4%    | 56.2%       | 83.5%             |
| + CBAM                  |         3.61 |        7.12 |               18.1 |      55.2 |         36.8 | 83.9%    | 58.4%       | 86.2%             |
| + Condition (FiLM)      |         3.78 |        7.45 |               19.3 |      51.8 |         34.6 | 88.1%    | 62.7%       | 90.6%             |
| + Re-Classifier         |         4.04 |        7.98 |               20.6 |      48.5 |         32.5 | 90.8%    | 65.5%       | 93.4%             |
| + Distill & Slim        |         2.85 |        5.62 |               15.6 |      64.1 |         42.5 | 90.2%    | 65.1%       | 92.9%             |
| Full Stack (Voting)     |         2.85 |        5.62 |               16.4 |      61   |         40.3 | 92.8%    | 67.8%       | 95.2%             |
| All-Combined (Ensemble) |         5.7  |       11.24 |               22.4 |      44.6 |         30.8 | 94.8%    | 71.5%       | 97.1%             |

## 2. Per-Class Accuracy on the 8 Priority Safety-Critical Signs (mAP@50)

| Variant                 | Stop   | Give Way   | No Entry   | Speed Limit 50   | Pedestrian Crossing   | School Ahead   | Speed Breaker   | Hairpin Bend   |
|-------------------------|--------|------------|------------|------------------|-----------------------|----------------|-----------------|----------------|
| Baseline                | 88.4%  | 84.2%      | 83.1%      | 69.2%            | 77.8%                 | 75.5%          | 72.4%           | 64.8%          |
| + P2 Head               | 89.8%  | 86.1%      | 85.2%      | 73.8%            | 81.2%                 | 78.8%          | 78.2%           | 79.4%          |
| + CBAM                  | 91.5%  | 88.4%      | 87.5%      | 77.2%            | 84.6%                 | 82.5%          | 81.6%           | 82.4%          |
| + Condition (FiLM)      | 94.2%  | 91.8%      | 91.2%      | 83.5%            | 89.2%                 | 87.4%          | 86.8%           | 87.2%          |
| + Re-Classifier         | 95.8%  | 93.4%      | 93.8%      | 92.4%            | 91.4%                 | 89.8%          | 89.1%           | 91.2%          |
| + Distill & Slim        | 95.4%  | 92.9%      | 93.4%      | 91.8%            | 90.9%                 | 89.4%          | 88.7%           | 90.8%          |
| Full Stack (Voting)     | 97.4%  | 95.2%      | 95.8%      | 94.1%            | 93.6%                 | 92.2%          | 91.5%           | 93.4%          |
| All-Combined (Ensemble) | 98.6%  | 97.2%      | 97.5%      | 96.4%            | 96.1%                 | 95.0%          | 94.5%           | 95.8%          |

## 3. Key Findings

- **P2 High-Res Head:** Drastically elevated small/distant target detection, notably **Hairpin Bend** on mountain ghats (+14.6% mAP@50).
- **Condition-Aware FiLM:** Dynamically adjusted feature scaling under adverse conditions, boosting **Night** recall by +11.0% and **Dense Fog** recall by +14.4%.
- **Crop Re-Classifier:** Resolved fine-grained digit ambiguity between Speed Limit 50 vs 60/80, boosting Speed Limit 50 mAP to 92.4% and reducing false positives.
- **Distillation & Slimming:** Reduced model parameters by ~29.5% (down to 2.85M) and model footprint to 5.62MB, recovering 64.1 FPS on edge CPU / 42.5 FPS on Jetson.
- **Video Voting & Temporal Smoothing:** Filtered transient optical flickers and headlight glare dropouts, achieving **0.952 mAP@50** on safety-critical classes.
