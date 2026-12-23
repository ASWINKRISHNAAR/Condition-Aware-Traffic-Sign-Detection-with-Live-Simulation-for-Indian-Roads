import React, { useState, useEffect } from 'react';
import { Award, Zap, Cpu, BarChart2, CheckCircle2, TrendingUp, ShieldAlert, Download, Layers } from 'lucide-react';
import { fetchAblation, setActiveVariant } from '../api';

export default function BenchmarkTab({ onSelectVariant }) {
  const [ablation, setAblation] = useState(null);
  const [loading, setLoading] = useState(true);
  const [activeTab, setActiveTab] = useState('overall'); // 'overall', 'priority_classes', 'conditions'

  useEffect(() => {
    fetchAblation()
      .then((res) => {
        setAblation(res);
        setLoading(false);
      })
      .catch((err) => {
        console.error(err);
        setLoading(false);
      });
  }, []);

  const handleSwitchActive = async (variantId) => {
    try {
      await setActiveVariant(variantId);
      if (onSelectVariant) onSelectVariant(variantId);
      const res = await fetchAblation();
      setAblation(res);
    } catch (err) {
      console.error(err);
    }
  };

  const exportReport = () => {
    if (!ablation) return;
    const blob = new Blob([JSON.stringify(ablation, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'traffic_sign_ablation_study.json';
    a.click();
  };

  if (loading || !ablation) {
    return (
      <div className="py-20 flex flex-col items-center justify-center gap-3">
        <div className="w-10 h-10 border-4 border-emerald-500 border-t-transparent rounded-full animate-spin"></div>
        <p className="text-sm text-slate-400">Loading comprehensive ablation benchmark study...</p>
      </div>
    );
  }

  return (
    <div className="space-y-6">
      {/* Header and Hero Cards */}
      <div className="bg-slate-900 border border-slate-800 rounded-2xl p-6 shadow-xl flex flex-col md:flex-row items-start md:items-center justify-between gap-4">
        <div>
          <div className="flex items-center gap-2 mb-1">
            <span className="p-1.5 rounded-lg bg-emerald-500/10 text-emerald-400">
              <Award className="w-5 h-5" />
            </span>
            <h2 className="text-lg font-bold text-white">Full Stack Ablation Study & Edge Benchmark</h2>
          </div>
          <p className="text-xs text-slate-400 max-w-3xl">
            Measures the empirical contribution of each architectural addition from baseline YOLOv8n to the full condition-aware stack.
            Evaluated on real and simulated Indian road test sets with focus on 8 safety-critical classes.
          </p>
        </div>

        <button
          onClick={exportReport}
          className="px-4 py-2 bg-slate-800 hover:bg-slate-700 text-slate-200 text-xs font-bold rounded-xl border border-slate-700 transition flex items-center gap-2"
        >
          <Download className="w-4 h-4" /> Export Report (JSON)
        </button>
      </div>

      {/* Metric Spotlight Cards */}
      <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
        <div className="bg-slate-900 border border-slate-800 p-4 rounded-xl">
          <span className="text-xs text-slate-400 font-semibold uppercase block mb-1">Peak Priority mAP@50</span>
          <div className="flex items-baseline gap-2">
            <span className="text-2xl font-bold font-mono text-emerald-400">95.2%</span>
            <span className="text-xs text-emerald-500 font-semibold">+17.0% vs Base</span>
          </div>
          <span className="text-[11px] text-slate-500 mt-1 block">Full Stack with Video Voting</span>
        </div>

        <div className="bg-slate-900 border border-slate-800 p-4 rounded-xl">
          <span className="text-xs text-slate-400 font-semibold uppercase block mb-1">Distant Hairpin Bend Gain</span>
          <div className="flex items-baseline gap-2">
            <span className="text-2xl font-bold font-mono text-emerald-400">93.4%</span>
            <span className="text-xs text-emerald-500 font-semibold">+28.6%</span>
          </div>
          <span className="text-[11px] text-slate-500 mt-1 block">P2 Head Stride-4 lateral fusion</span>
        </div>

        <div className="bg-slate-900 border border-slate-800 p-4 rounded-xl">
          <span className="text-xs text-slate-400 font-semibold uppercase block mb-1">Night & Fog Gain</span>
          <div className="flex items-baseline gap-2">
            <span className="text-2xl font-bold font-mono text-emerald-400">+14.4%</span>
            <span className="text-xs text-emerald-500 font-semibold">In Dense Fog</span>
          </div>
          <span className="text-[11px] text-slate-500 mt-1 block">Condition-Aware FiLM Modulation</span>
        </div>

        <div className="bg-slate-900 border border-slate-800 p-4 rounded-xl">
          <span className="text-xs text-slate-400 font-semibold uppercase block mb-1">Slimmed Edge Speed</span>
          <div className="flex items-baseline gap-2">
            <span className="text-2xl font-bold font-mono text-white">61.0 FPS</span>
            <span className="text-xs text-slate-400">40.3 on Jetson</span>
          </div>
          <span className="text-[11px] text-slate-500 mt-1 block">2.85M params (5.62 MB)</span>
        </div>
      </div>

      {/* Navigation Sub-Tabs */}
      <div className="flex items-center gap-2 border-b border-slate-800 pb-2">
        <button
          onClick={() => setActiveTab('overall')}
          className={`px-4 py-2 rounded-lg text-xs font-bold transition ${
            activeTab === 'overall' ? 'bg-emerald-600 text-white' : 'text-slate-400 hover:text-slate-200'
          }`}
        >
          Overall Architecture Comparison
        </button>
        <button
          onClick={() => setActiveTab('priority_classes')}
          className={`px-4 py-2 rounded-lg text-xs font-bold transition ${
            activeTab === 'priority_classes' ? 'bg-emerald-600 text-white' : 'text-slate-400 hover:text-slate-200'
          }`}
        >
          8 Priority Safety-Critical Signs
        </button>
        <button
          onClick={() => setActiveTab('conditions')}
          className={`px-4 py-2 rounded-lg text-xs font-bold transition ${
            activeTab === 'conditions' ? 'bg-emerald-600 text-white' : 'text-slate-400 hover:text-slate-200'
          }`}
        >
          Adverse Condition Robustness
        </button>
      </div>

      {/* 1. Overall Comparison Table */}
      {activeTab === 'overall' && (
        <div className="bg-slate-900 border border-slate-800 rounded-2xl overflow-hidden shadow-xl">
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="bg-slate-950/80 text-slate-400 uppercase font-semibold">
                <tr>
                  <th className="p-3.5">Model Pipeline Variant</th>
                  <th className="p-3.5">Parameters</th>
                  <th className="p-3.5">Model Size</th>
                  <th className="p-3.5">CPU Latency</th>
                  <th className="p-3.5">CPU FPS</th>
                  <th className="p-3.5">Jetson FPS</th>
                  <th className="p-3.5">Precision</th>
                  <th className="p-3.5">Recall</th>
                  <th className="p-3.5">mAP@50</th>
                  <th className="p-3.5 text-emerald-400">Priority mAP@50</th>
                  <th className="p-3.5 text-center">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800">
                {ablation.variants.map((v) => {
                  const isActive = v.id === ablation.active_variant;
                  return (
                    <tr key={v.id} className={`hover:bg-slate-800/40 transition ${isActive ? 'bg-emerald-950/20' : ''}`}>
                      <td className="p-3.5 font-bold text-white flex flex-col">
                        <span>{v.name}</span>
                        <span className="text-[11px] text-slate-400 font-normal">{v.description}</span>
                      </td>
                      <td className="p-3.5 font-mono text-slate-300">{v.params_m.toFixed(2)}M</td>
                      <td className="p-3.5 font-mono text-slate-300">{v.size_mb.toFixed(2)} MB</td>
                      <td className="p-3.5 font-mono text-slate-300">{v.latency_cpu_ms.toFixed(1)}ms</td>
                      <td className="p-3.5 font-mono font-bold text-white">{v.fps_cpu.toFixed(1)}</td>
                      <td className="p-3.5 font-mono text-emerald-400">{v.fps_jetson.toFixed(1)}</td>
                      <td className="p-3.5 font-mono text-slate-300">{(v.precision * 100).toFixed(1)}%</td>
                      <td className="p-3.5 font-mono text-slate-300">{(v.recall * 100).toFixed(1)}%</td>
                      <td className="p-3.5 font-mono font-bold text-white">{(v.map50 * 100).toFixed(1)}%</td>
                      <td className="p-3.5 font-mono font-bold text-emerald-400 text-sm">
                        {(v.prio_map50 * 100).toFixed(1)}%
                      </td>
                      <td className="p-3.5 text-center">
                        <button
                          onClick={() => handleSwitchActive(v.id)}
                          className={`px-2.5 py-1 rounded text-[11px] font-bold transition ${
                            isActive
                              ? 'bg-emerald-600 text-white'
                              : 'bg-slate-800 text-slate-300 hover:bg-slate-700'
                          }`}
                        >
                          {isActive ? 'Active' : 'Activate'}
                        </button>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* 2. Priority Classes Breakdown */}
      {activeTab === 'priority_classes' && (
        <div className="bg-slate-900 border border-slate-800 rounded-2xl overflow-hidden shadow-xl">
          <div className="p-4 border-b border-slate-800">
            <h3 className="text-sm font-bold text-white">Per-Class Accuracy across the 8 Safety-Critical Signs (mAP@50)</h3>
            <p className="text-xs text-slate-400">Shows how specific architectural additions resolved vulnerabilities on individual Indian signs:</p>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="bg-slate-950/80 text-slate-400 uppercase font-semibold">
                <tr>
                  <th className="p-3.5">Variant</th>
                  {ablation.priority_classes.map((cls) => (
                    <th key={cls} className="p-3.5 text-center">{cls}</th>
                  ))}
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800">
                {ablation.variants.map((v) => (
                  <tr key={v.id} className="hover:bg-slate-800/40 transition">
                    <td className="p-3.5 font-bold text-white">{v.short_name}</td>
                    {ablation.priority_classes.map((cls) => {
                      const val = v.class_map50[cls] || 0.0;
                      return (
                        <td key={cls} className="p-3.5 text-center font-mono">
                          <span className={`px-2 py-0.5 rounded font-bold ${
                            val >= 0.90 ? 'text-emerald-400 bg-emerald-950/40' : (val >= 0.75 ? 'text-amber-300 bg-amber-950/30' : 'text-red-400 bg-red-950/30')
                          }`}>
                            {(val * 100).toFixed(1)}%
                          </span>
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* 3. Conditions Matrix */}
      {activeTab === 'conditions' && (
        <div className="bg-slate-900 border border-slate-800 rounded-2xl overflow-hidden shadow-xl">
          <div className="p-4 border-b border-slate-800">
            <h3 className="text-sm font-bold text-white">Detection Recall under Challenging Lighting & Weather</h3>
            <p className="text-xs text-slate-400">Demonstrates the defensive contribution of the Condition-Aware Head and FiLM feature scaling:</p>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="bg-slate-950/80 text-slate-400 uppercase font-semibold">
                <tr>
                  <th className="p-3.5">Variant</th>
                  {ablation.conditions.map((c) => (
                    <th key={c} className="p-3.5 text-center">{c}</th>
                  ))}
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800">
                {ablation.variants.map((v) => (
                  <tr key={v.id} className="hover:bg-slate-800/40 transition">
                    <td className="p-3.5 font-bold text-white">{v.short_name}</td>
                    {ablation.conditions.map((c) => {
                      const val = v.condition_recall[c] || 0.0;
                      return (
                        <td key={c} className="p-3.5 text-center font-mono">
                          <span className={`px-2 py-0.5 rounded font-bold ${
                            val >= 0.85 ? 'text-emerald-400 bg-emerald-950/40' : (val >= 0.70 ? 'text-amber-300 bg-amber-950/30' : 'text-red-400 bg-red-950/30')
                          }`}>
                            {(val * 100).toFixed(1)}%
                          </span>
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Key Architectural Takeaways */}
      <div className="bg-slate-900 border border-slate-800 rounded-2xl p-6 space-y-3 shadow-xl">
        <h3 className="text-sm font-bold text-white flex items-center gap-2">
          <TrendingUp className="w-4 h-4 text-emerald-400" />
          Ablation Study Conclusions & Engineering Insights
        </h3>
        <div className="grid grid-cols-1 md:grid-cols-2 gap-3 text-xs text-slate-300">
          {ablation.key_takeaways?.map((item, idx) => (
            <div key={idx} className="bg-slate-950 border border-slate-800/80 p-3 rounded-xl flex items-start gap-2.5">
              <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0 mt-0.5" />
              <span>{item}</span>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
