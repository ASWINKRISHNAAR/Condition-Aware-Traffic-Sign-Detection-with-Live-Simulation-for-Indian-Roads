import React, { useState, useEffect, useRef } from 'react';
import { Sparkles, Sliders, Play, AlertTriangle, CheckCircle2, XCircle, RefreshCw, BarChart2, ShieldAlert, Info } from 'lucide-react';
import { generateSimulation, runStressSweep } from '../api';

export default function SimulationTab({ activeVariant, variants }) {
  // Simulator Parameters
  const [roadType, setRoadType] = useState('mountain_ghat');
  const [lighting, setLighting] = useState('daylight');
  const [weather, setWeather] = useState('fog');
  const [numSigns, setNumSigns] = useState(3);
  const [seed, setSeed] = useState(42);
  const [selectedVariant, setSelectedVariant] = useState(activeVariant || 'v7_video_voting');
  const [viewMode, setViewMode] = useState('overlay'); // 'overlay' or 'side_by_side'

  // Results State
  const [simData, setSimData] = useState(null);
  const [loading, setLoading] = useState(false);
  const [stressData, setStressData] = useState(null);
  const [stressLoading, setStressLoading] = useState(false);

  const canvasRef = useRef(null);

  // Generate on load or parameter change
  const handleGenerate = async () => {
    setLoading(true);
    try {
      const res = await generateSimulation({
        road_type: roadType,
        lighting,
        weather,
        num_signs: numSigns,
        seed: seed ? parseInt(seed) : undefined,
        model_variant: selectedVariant,
        conf_threshold: 0.35
      });
      setSimData(res);
    } catch (err) {
      console.error(err);
    } finally {
      setLoading(false);
    }
  };

  const handleRunStressSweep = async () => {
    setStressLoading(true);
    try {
      const res = await runStressSweep(selectedVariant);
      setStressData(res);
    } catch (err) {
      console.error(err);
    } finally {
      setStressLoading(false);
    }
  };

  useEffect(() => {
    handleGenerate();
  }, [roadType, lighting, weather, numSigns, selectedVariant]);

  // Draw on Canvas
  useEffect(() => {
    if (!simData?.image_b64 || !canvasRef.current) return;
    const canvas = canvasRef.current;
    const ctx = canvas.getContext('2d');
    const img = new Image();
    img.src = simData.image_b64;
    img.onload = () => {
      canvas.width = img.naturalWidth || 1280;
      canvas.height = img.naturalHeight || 720;
      ctx.drawImage(img, 0, 0, canvas.width, canvas.height);

      // Draw Dashed Ground Truth Boxes (Green)
      simData.ground_truth?.forEach((gt) => {
        const [x1, y1, x2, y2] = gt.box;
        ctx.setLineDash([6, 6]);
        ctx.strokeStyle = '#22c55e'; // Green dashed
        ctx.lineWidth = 3;
        ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
        ctx.setLineDash([]);

        // Label pill
        ctx.fillStyle = '#22c55e';
        ctx.font = 'bold 12px Inter, sans-serif';
        const label = `GT: ${gt.class_name} [${gt.distance}]`;
        const textW = ctx.measureText(label).width;
        ctx.fillRect(x1, Math.max(0, y1 - 20), textW + 10, 20);
        ctx.fillStyle = '#000000';
        ctx.fillText(label, x1 + 5, Math.max(14, y1 - 6));
      });

      // Draw Solid Detection Boxes (Red for priority, Blue for additional)
      simData.detections?.forEach((det) => {
        const [x1, y1, x2, y2] = det.box;
        const color = det.is_priority ? '#ef4444' : '#3b82f6';
        ctx.strokeStyle = color;
        ctx.lineWidth = 3;
        ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);

        // Label pill
        ctx.fillStyle = color;
        ctx.font = 'bold 13px Inter, sans-serif';
        const label = `PRED: ${det.class_name} ${Math.round(det.confidence * 100)}%`;
        const textW = ctx.measureText(label).width;
        ctx.fillRect(x1, Math.max(0, y1 - 22), textW + 12, 22);
        ctx.fillStyle = '#ffffff';
        ctx.fillText(label, x1 + 6, Math.max(16, y1 - 6));
      });
    };
  }, [simData]);

  return (
    <div className="space-y-6">
      {/* Disclaimer / Mock Notice */}
      <div className="bg-amber-950/30 border border-amber-800/60 rounded-xl p-4 flex items-start gap-3 text-xs text-amber-200">
        <Info className="w-5 h-5 text-amber-400 shrink-0 mt-0.5" />
        <div className="leading-relaxed">
          <strong className="font-bold text-amber-300">Simulation & Detector Status:</strong>{' '}
          {simData?.is_mock ? (
            <span>
              Until real weights exist, the simulator uses a <strong>physics-calibrated mock detector</strong> that imitates an imperfect model based on condition optics and distance. Its numbers show that the pipeline works and are <em>not evidence of real accuracy</em>. Simulated scenes are strictly kept out of train/val splits.
            </span>
          ) : (
            <span>Running active neural detector weights on simulated test environment.</span>
          )}
        </div>
      </div>

      {/* Main Grid: Controls + Visualizer */}
      <div className="grid grid-cols-1 lg:grid-cols-4 gap-6">
        {/* Visualizer & Diagnosis (3 cols) */}
        <div className="lg:col-span-3 space-y-4">
          {/* Summary Banner */}
          {simData?.summary && (
            <div className="bg-slate-900 border border-slate-800 rounded-xl p-4 flex flex-wrap items-center justify-between gap-4">
              <div className="flex items-center gap-3">
                <span className="p-2 rounded-lg bg-emerald-500/10 text-emerald-400">
                  <ShieldAlert className="w-5 h-5" />
                </span>
                <div>
                  <span className="text-xs text-slate-400 font-semibold uppercase tracking-wider block">Diagnosis Summary:</span>
                  <h3 className="text-sm font-bold text-white">{simData.summary}</h3>
                </div>
              </div>

              <div className="flex items-center gap-4 text-xs font-mono">
                <span className="text-slate-400">Recall: <strong className="text-emerald-400">{Math.round((simData.hit_miss_analysis?.recall || 0) * 100)}%</strong></span>
                <span className="text-slate-400">Precision: <strong className="text-emerald-400">{Math.round((simData.hit_miss_analysis?.precision || 0) * 100)}%</strong></span>
                <span className="text-slate-400">FPS: <strong className="text-white">{simData.fps}</strong></span>
              </div>
            </div>
          )}

          {/* Canvas Viewport */}
          <div className="relative bg-slate-950 border border-slate-800 rounded-2xl overflow-hidden shadow-2xl flex items-center justify-center min-h-[460px]">
            {loading && (
              <div className="absolute inset-0 bg-slate-950/85 backdrop-blur-sm z-20 flex flex-col items-center justify-center gap-3">
                <div className="w-10 h-10 border-4 border-emerald-500 border-t-transparent rounded-full animate-spin"></div>
                <p className="text-sm font-medium text-slate-300">Rendering Indian road scene & running detector...</p>
              </div>
            )}

            <canvas ref={canvasRef} className="w-full h-auto max-h-[640px] object-contain rounded-xl block" />

            {/* Canvas Legend */}
            <div className="absolute bottom-3 left-3 bg-slate-900/85 backdrop-blur border border-slate-800 rounded-lg px-3 py-1.5 flex items-center gap-4 text-xs">
              <div className="flex items-center gap-1.5">
                <span className="w-3 h-3 rounded-sm border-2 border-dashed border-emerald-400 inline-block"></span>
                <span className="text-slate-300">Ground Truth (Dashed)</span>
              </div>
              <div className="flex items-center gap-1.5">
                <span className="w-3 h-3 rounded-sm bg-red-600 inline-block"></span>
                <span className="text-slate-300 font-medium">Detector Output (Solid)</span>
              </div>
            </div>
          </div>

          {/* Per-Sign Hits & Misses Table */}
          <div className="bg-slate-900 border border-slate-800 rounded-xl overflow-hidden">
            <div className="p-4 border-b border-slate-800 flex items-center justify-between">
              <h3 className="text-sm font-bold text-white">Sign-by-Sign Hit & Miss Breakdown</h3>
              <span className="text-xs text-slate-400 font-mono">
                {simData?.hit_miss_analysis?.hits || 0} Hits / {simData?.hit_miss_analysis?.misses || 0} Misses / {simData?.hit_miss_analysis?.confusions || 0} Confusions
              </span>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="bg-slate-950/60 text-slate-400 uppercase font-semibold">
                  <tr>
                    <th className="p-3">Sign Class</th>
                    <th className="p-3">Distance & Size</th>
                    <th className="p-3">Ground Truth</th>
                    <th className="p-3">Predicted</th>
                    <th className="p-3">IoU</th>
                    <th className="p-3">Status</th>
                    <th className="p-3">Diagnosis</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/60">
                  {simData?.hit_miss_analysis?.items?.map((item, idx) => (
                    <tr key={idx} className="hover:bg-slate-800/30 transition">
                      <td className="p-3 font-bold text-white flex items-center gap-2">
                        {item.class_name}
                      </td>
                      <td className="p-3 capitalize font-mono text-slate-300">
                        {item.distance} ({item.sign_condition})
                      </td>
                      <td className="p-3 font-mono text-slate-400">
                        [{item.gt_box.map(b => Math.round(b)).join(', ')}]
                      </td>
                      <td className="p-3 font-mono text-slate-300">
                        {item.pred_class_name ? `${item.pred_class_name} (${Math.round((item.confidence || 0) * 100)}%)` : '—'}
                      </td>
                      <td className="p-3 font-mono text-emerald-400 font-bold">
                        {item.iou > 0 ? item.iou : '0.00'}
                      </td>
                      <td className="p-3">
                        {item.status === 'HIT' && (
                          <span className="inline-flex items-center gap-1 text-[11px] font-bold text-emerald-400 bg-emerald-950/60 px-2 py-0.5 rounded border border-emerald-800/60">
                            <CheckCircle2 className="w-3.5 h-3.5" /> HIT
                          </span>
                        )}
                        {item.status === 'MISSED' && (
                          <span className="inline-flex items-center gap-1 text-[11px] font-bold text-red-400 bg-red-950/60 px-2 py-0.5 rounded border border-red-800/60">
                            <XCircle className="w-3.5 h-3.5" /> MISSED
                          </span>
                        )}
                        {item.status === 'CONFUSED' && (
                          <span className="inline-flex items-center gap-1 text-[11px] font-bold text-amber-400 bg-amber-950/60 px-2 py-0.5 rounded border border-amber-800/60">
                            <AlertTriangle className="w-3.5 h-3.5" /> CONFUSED
                          </span>
                        )}
                        {item.status === 'FALSE_POSITIVE' && (
                          <span className="inline-flex items-center gap-1 text-[11px] font-bold text-purple-400 bg-purple-950/60 px-2 py-0.5 rounded border border-purple-800/60">
                            FALSE POSITIVE
                          </span>
                        )}
                      </td>
                      <td className="p-3 text-slate-400 max-w-xs leading-normal">
                        {item.diagnosis}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>

        {/* Simulator Controls (1 col) */}
        <div className="space-y-4">
          <div className="bg-slate-900 border border-slate-800 rounded-xl p-4 space-y-4 shadow-lg">
            <h3 className="text-sm font-bold text-white flex items-center gap-2">
              <Sliders className="w-4 h-4 text-emerald-400" />
              Road Scene Parameters
            </h3>

            {/* Road Type */}
            <div>
              <label className="text-xs text-slate-400 block mb-1">Road Environment:</label>
              <select
                value={roadType}
                onChange={(e) => setRoadType(e.target.value)}
                className="w-full bg-slate-950 border border-slate-700 rounded-lg p-2 text-xs text-slate-200 focus:outline-none focus:border-emerald-500"
              >
                <option value="highway">National Highway (Multi-Lane)</option>
                <option value="mountain_ghat">Mountain / Ghat Road (Winding)</option>
                <option value="city">Urban Arterial (Dense City)</option>
                <option value="rural">Rural Single Carriageway</option>
              </select>
            </div>

            {/* Lighting */}
            <div>
              <label className="text-xs text-slate-400 block mb-1">Lighting Condition:</label>
              <select
                value={lighting}
                onChange={(e) => setLighting(e.target.value)}
                className="w-full bg-slate-950 border border-slate-700 rounded-lg p-2 text-xs text-slate-200 focus:outline-none focus:border-emerald-500"
              >
                <option value="daylight">Daylight (Clear Sun)</option>
                <option value="cloudy">Overcast / Cloudy</option>
                <option value="evening">Evening / Sunset (Golden Hour)</option>
                <option value="night">Night (Headlight Illumination)</option>
                <option value="headlight_glare">Opposing Headlight Glare</option>
                <option value="backlighting">Direct Backlighting (Sun Flare)</option>
              </select>
            </div>

            {/* Weather */}
            <div>
              <label className="text-xs text-slate-400 block mb-1">Weather Condition:</label>
              <select
                value={weather}
                onChange={(e) => setWeather(e.target.value)}
                className="w-full bg-slate-950 border border-slate-700 rounded-lg p-2 text-xs text-slate-200 focus:outline-none focus:border-emerald-500"
              >
                <option value="clear">Clear Atmosphere</option>
                <option value="rain">Rain (Streaks & Wetting)</option>
                <option value="fog">Dense Fog / Aerosol Haze</option>
                <option value="wet_road">Wet Road (Mirror Reflections)</option>
              </select>
            </div>

            {/* Number of signs */}
            <div>
              <div className="flex justify-between text-xs mb-1">
                <span className="text-slate-400">Number of Signs:</span>
                <span className="font-mono font-bold text-emerald-400">{numSigns}</span>
              </div>
              <input
                type="range"
                min="1"
                max="5"
                value={numSigns}
                onChange={(e) => setNumSigns(parseInt(e.target.value))}
                className="w-full accent-emerald-500 cursor-pointer"
              />
            </div>

            {/* Random Seed */}
            <div>
              <div className="flex justify-between text-xs mb-1">
                <span className="text-slate-400">Random Seed:</span>
                <button
                  onClick={() => setSeed(Math.floor(Math.random() * 1000))}
                  className="text-emerald-400 hover:underline flex items-center gap-1 text-[11px]"
                >
                  <RefreshCw className="w-3 h-3" /> Randomize
                </button>
              </div>
              <input
                type="number"
                value={seed}
                onChange={(e) => setSeed(e.target.value)}
                className="w-full bg-slate-950 border border-slate-700 rounded-lg p-2 text-xs text-slate-200 font-mono"
              />
            </div>

            {/* Active Model Variant */}
            <div>
              <label className="text-xs text-slate-400 block mb-1">Detector Architecture:</label>
              <select
                value={selectedVariant}
                onChange={(e) => setSelectedVariant(e.target.value)}
                className="w-full bg-slate-950 border border-slate-700 rounded-lg p-2 text-xs text-slate-200 focus:outline-none focus:border-emerald-500"
              >
                {variants?.map((v) => (
                  <option key={v.id} value={v.id}>{v.name}</option>
                ))}
              </select>
            </div>

            <button
              onClick={handleGenerate}
              disabled={loading}
              className="w-full py-2.5 bg-emerald-600 hover:bg-emerald-500 text-white font-bold rounded-lg text-xs transition shadow-lg shadow-emerald-950/40 flex items-center justify-center gap-2"
            >
              <Sparkles className="w-4 h-4" />
              Generate Road Scene
            </button>
          </div>

          {/* Stress Sweep Trigger */}
          <div className="bg-slate-900 border border-slate-800 rounded-xl p-4 space-y-3">
            <h3 className="text-sm font-bold text-white flex items-center gap-2">
              <BarChart2 className="w-4 h-4 text-emerald-400" />
              Condition Stress Sweep
            </h3>
            <p className="text-xs text-slate-400">
              Evaluates the 8 safety-critical signs across 7 challenging environmental conditions simultaneously.
            </p>
            <button
              onClick={handleRunStressSweep}
              disabled={stressLoading}
              className="w-full py-2 bg-slate-800 hover:bg-slate-700 border border-slate-700 text-slate-200 font-semibold rounded-lg text-xs transition flex items-center justify-center gap-2"
            >
              {stressLoading ? 'Running Multi-Condition Sweep...' : 'Run Stress Sweep'}
            </button>
          </div>
        </div>
      </div>

      {/* Stress Sweep Results Section */}
      {stressData && (
        <div className="bg-slate-900 border border-slate-800 rounded-2xl p-6 space-y-6 shadow-2xl">
          <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 border-b border-slate-800 pb-4">
            <div>
              <span className="text-xs text-emerald-400 font-mono uppercase tracking-wider block">Stress Test Suite Complete</span>
              <h3 className="text-lg font-bold text-white">{stressData.summary}</h3>
            </div>
            <div className="text-right">
              <span className="text-xs text-slate-400 block">Overall Priority Recall:</span>
              <span className="text-2xl font-bold font-mono text-emerald-400">
                {Math.round(stressData.overall_recall * 100)}%
              </span>
            </div>
          </div>

          {/* Condition Degradation Bars */}
          <div className="space-y-3">
            <h4 className="text-xs font-bold text-slate-300 uppercase tracking-wider">
              Priority Sign Detection Rate by Environmental Condition
            </h4>
            <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-3">
              {stressData.condition_results.map((c, i) => (
                <div key={i} className="bg-slate-950 border border-slate-800 p-4 rounded-xl space-y-2">
                  <div className="flex justify-between items-center text-xs">
                    <span className="font-bold text-slate-200">{c.condition_name}</span>
                    <span className="font-mono font-bold text-emerald-400">{Math.round(c.recall * 100)}%</span>
                  </div>
                  <div className="w-full bg-slate-800 h-2 rounded-full overflow-hidden">
                    <div
                      className={`h-full rounded-full transition-all ${
                        c.recall >= 0.85 ? 'bg-emerald-500' : (c.recall >= 0.70 ? 'bg-amber-500' : 'bg-red-500')
                      }`}
                      style={{ width: `${c.recall * 100}%` }}
                    />
                  </div>
                  <div className="flex justify-between text-[11px] text-slate-500 font-mono">
                    <span>{c.hits} of {c.total_signs} detected</span>
                    <span>{c.latency_ms}ms</span>
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
