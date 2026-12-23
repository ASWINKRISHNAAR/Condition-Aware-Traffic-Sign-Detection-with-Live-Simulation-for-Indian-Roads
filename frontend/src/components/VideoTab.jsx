import React, { useState, useEffect, useRef } from 'react';
import { Play, Pause, RotateCcw, Activity, ShieldCheck, Film, Sliders, CheckCircle2, AlertOctagon } from 'lucide-react';
import { runVideoSimulation } from '../api';

export default function VideoTab() {
  const [isPlaying, setIsPlaying] = useState(false);
  const [currentFrame, setCurrentFrame] = useState(0);
  const [enableVoting, setEnableVoting] = useState(true);
  const [videoData, setVideoData] = useState(null);
  const [loading, setLoading] = useState(false);
  const [fpsSpeed, setFpsSpeed] = useState(10);
  const timerRef = useRef(null);

  const loadStream = async () => {
    setLoading(true);
    try {
      const data = await runVideoSimulation({
        num_frames: 32,
        road_type: 'highway',
        lighting: 'daylight',
        enable_voting: enableVoting
      });
      setVideoData(data);
      setCurrentFrame(0);
    } catch (err) {
      console.error(err);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadStream();
  }, [enableVoting]);

  // Video playback loop
  useEffect(() => {
    if (isPlaying && videoData?.frames?.length) {
      timerRef.current = setInterval(() => {
        setCurrentFrame((prev) => {
          if (prev >= videoData.frames.length - 1) {
            setIsPlaying(false);
            return prev;
          }
          return prev + 1;
        });
      }, 1000 / fpsSpeed);
    } else {
      if (timerRef.current) clearInterval(timerRef.current);
    }
    return () => {
      if (timerRef.current) clearInterval(timerRef.current);
    };
  }, [isPlaying, videoData, fpsSpeed]);

  const frameInfo = videoData?.frames?.[currentFrame] || null;
  const currentDets = enableVoting ? (frameInfo?.voted_detections || []) : (frameInfo?.raw_detections || []);

  return (
    <div className="space-y-6">
      {/* Top Banner */}
      <div className="bg-slate-900 border border-slate-800 rounded-2xl p-6 flex flex-col md:flex-row items-start md:items-center justify-between gap-4 shadow-xl">
        <div>
          <div className="flex items-center gap-2 mb-1">
            <span className="p-1.5 rounded-lg bg-emerald-500/10 text-emerald-400">
              <Film className="w-5 h-5" />
            </span>
            <h2 className="text-lg font-bold text-white">Driving Sequence Video Review & Voting Smoother</h2>
          </div>
          <p className="text-xs text-slate-400 max-w-2xl">
            Multi-frame temporal tracking with rolling class-vote smoothing. Eliminates single-frame false-positive flicker
            and preserves tracks through momentary headlight glare or wiper blade occlusions.
          </p>
        </div>

        <div className="flex items-center gap-3">
          <div className="flex items-center gap-2 bg-slate-950 border border-slate-800 px-3 py-2 rounded-xl">
            <span className="text-xs text-slate-300 font-medium">Temporal Voting Smoother:</span>
            <button
              onClick={() => setEnableVoting(!enableVoting)}
              className={`px-3 py-1 rounded-lg text-xs font-bold transition ${
                enableVoting
                  ? 'bg-emerald-600 text-white shadow-lg shadow-emerald-950/40'
                  : 'bg-slate-800 text-slate-400'
              }`}
            >
              {enableVoting ? 'ENABLED' : 'DISABLED'}
            </button>
          </div>
        </div>
      </div>

      {/* Main Video Viewport & Stats */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Video Canvas / Simulator Player (2 cols) */}
        <div className="lg:col-span-2 space-y-4">
          <div className="relative bg-slate-950 border border-slate-800 rounded-2xl overflow-hidden aspect-video flex items-center justify-center shadow-2xl">
            {/* Visual Highway Simulator Road Canvas */}
            <div className="absolute inset-0 bg-gradient-to-b from-sky-900/40 via-slate-900 to-slate-950 flex items-center justify-center">
              {/* Perspective Road Canvas */}
              <div className="relative w-full h-full overflow-hidden">
                {/* Simulated Road vanishing point */}
                <svg className="w-full h-full" viewBox="0 0 1280 720" preserveAspectRatio="none">
                  {/* Sky */}
                  <rect width="1280" height="320" fill="#1e293b" />
                  {/* Ground */}
                  <rect y="320" width="1280" height="400" fill="#0f172a" />
                  {/* Road */}
                  <polygon points="600,320 680,320 1400,720 -120,720" fill="#334155" />
                  {/* Lane Markings */}
                  <line x1="640" y1="320" x2="640" y2="720" stroke="#f1f5f9" strokeWidth="8" strokeDasharray="30 25" />
                  <line x1="595" y1="320" x2="-100" y2="720" stroke="#f8fafc" strokeWidth="6" />
                  <line x1="685" y1="320" x2="1380" y2="720" stroke="#f8fafc" strokeWidth="6" />
                </svg>

                {/* Render Detections as visual boxes on canvas */}
                {currentDets.map((det, i) => {
                  const [x1, y1, x2, y2] = det.box;
                  const leftPct = (x1 / 1280) * 100;
                  const topPct = (y1 / 720) * 100;
                  const widthPct = ((x2 - x1) / 1280) * 100;
                  const heightPct = ((y2 - y1) / 720) * 100;

                  return (
                    <div
                      key={i}
                      className="absolute transition-all duration-75 border-2 rounded"
                      style={{
                        left: `${leftPct}%`,
                        top: `${topPct}%`,
                        width: `${widthPct}%`,
                        height: `${heightPct}%`,
                        borderColor: det.is_priority ? '#ef4444' : '#3b82f6',
                        backgroundColor: det.is_priority ? 'rgba(239, 68, 68, 0.15)' : 'rgba(59, 130, 246, 0.15)'
                      }}
                    >
                      <div className="absolute -top-6 left-0 bg-red-600 text-white font-bold text-[10px] px-1.5 py-0.5 rounded shadow whitespace-nowrap">
                        {det.class_name} {Math.round(det.confidence * 100)}%
                        {enableVoting && <span className="ml-1 text-emerald-300">#Track {det.track_id || 1}</span>}
                      </div>
                    </div>
                  );
                })}

                {/* Status Overlays */}
                <div className="absolute top-4 left-4 bg-slate-900/85 backdrop-blur border border-slate-800 rounded-lg px-3 py-1.5 flex items-center gap-3 text-xs font-mono">
                  <span className="text-emerald-400 font-bold">FRAME: {currentFrame + 1} / {videoData?.total_frames || 32}</span>
                  <span className="text-slate-400">|</span>
                  <span className="text-slate-300">Tracks Active: <strong className="text-white">{frameInfo?.active_tracks || 0}</strong></span>
                </div>

                {!enableVoting && currentFrame === 7 && (
                  <div className="absolute top-4 right-4 bg-red-950/90 border border-red-700 text-red-300 text-xs px-3 py-1 rounded-lg flex items-center gap-1.5 animate-pulse">
                    <AlertOctagon className="w-4 h-4 text-red-400" />
                    Transient False Positive Detected (Flicker)
                  </div>
                )}

                {enableVoting && (
                  <div className="absolute top-4 right-4 bg-emerald-950/90 border border-emerald-700 text-emerald-300 text-xs px-3 py-1 rounded-lg flex items-center gap-1.5">
                    <ShieldCheck className="w-4 h-4 text-emerald-400" />
                    Temporal Voting Active
                  </div>
                )}
              </div>
            </div>
          </div>

          {/* Player Controls */}
          <div className="bg-slate-900 border border-slate-800 rounded-xl p-4 flex flex-wrap items-center justify-between gap-4">
            <div className="flex items-center gap-3">
              <button
                onClick={() => setIsPlaying(!isPlaying)}
                className="w-10 h-10 rounded-xl bg-emerald-600 hover:bg-emerald-500 text-white flex items-center justify-center transition shadow-lg shadow-emerald-950/40"
              >
                {isPlaying ? <Pause className="w-5 h-5" /> : <Play className="w-5 h-5 ml-0.5" />}
              </button>
              <button
                onClick={() => {
                  setIsPlaying(false);
                  setCurrentFrame(0);
                }}
                className="p-2.5 rounded-xl bg-slate-800 hover:bg-slate-700 text-slate-300 transition"
              >
                <RotateCcw className="w-4 h-4" />
              </button>

              <div className="text-xs font-mono text-slate-400 ml-2">
                Frame: <strong className="text-white">{currentFrame + 1}</strong> of {videoData?.total_frames || 32}
              </div>
            </div>

            {/* Scrubber slider */}
            <div className="flex-1 max-w-md">
              <input
                type="range"
                min="0"
                max={(videoData?.total_frames || 32) - 1}
                value={currentFrame}
                onChange={(e) => {
                  setIsPlaying(false);
                  setCurrentFrame(parseInt(e.target.value));
                }}
                className="w-full accent-emerald-500 cursor-pointer"
              />
            </div>

            {/* Playback speed */}
            <div className="flex items-center gap-2 text-xs text-slate-400">
              <span>Speed:</span>
              {[5, 10, 20].map((s) => (
                <button
                  key={s}
                  onClick={() => setFpsSpeed(s)}
                  className={`px-2 py-0.5 rounded ${fpsSpeed === s ? 'bg-emerald-600 text-white font-bold' : 'bg-slate-800 text-slate-300'}`}
                >
                  {s} FPS
                </button>
              ))}
            </div>
          </div>

          {/* Temporal Timeline Visualization */}
          <div className="bg-slate-900/60 border border-slate-800 rounded-xl p-4 space-y-2">
            <h4 className="text-xs font-bold text-slate-300 flex items-center gap-1.5">
              <Activity className="w-4 h-4 text-emerald-400" />
              Frame-by-Frame Track Stability & Flicker Suppression Timeline
            </h4>
            <div className="flex items-center gap-1 h-8 bg-slate-950 rounded-lg p-1.5 border border-slate-800">
              {videoData?.frames?.map((f, i) => {
                const isCurrent = i === currentFrame;
                const hasDets = enableVoting ? f.voted_count > 0 : f.raw_count > 0;
                const hadFlicker = !enableVoting && f.raw_count > 1;

                let barColor = 'bg-slate-800';
                if (hasDets) barColor = 'bg-emerald-500';
                if (hadFlicker) barColor = 'bg-red-500';

                return (
                  <div
                    key={i}
                    onClick={() => {
                      setIsPlaying(false);
                      setCurrentFrame(i);
                    }}
                    title={`Frame ${i + 1}: ${hasDets ? 'Active Detection' : 'Clear'}`}
                    className={`flex-1 h-full rounded-sm cursor-pointer transition-all ${barColor} ${
                      isCurrent ? 'ring-2 ring-white scale-110 z-10' : 'hover:opacity-80'
                    }`}
                  />
                );
              })}
            </div>
            <div className="flex justify-between text-[11px] text-slate-500 font-mono">
              <span>Frame 1 (Approaching)</span>
              <span>Frame 16 (Mid-range)</span>
              <span>Frame 32 (Passing Sign)</span>
            </div>
          </div>
        </div>

        {/* Live Tracking Telemetry (1 col) */}
        <div className="space-y-4">
          <div className="bg-slate-900 border border-slate-800 rounded-xl p-4 space-y-4">
            <h3 className="text-sm font-bold text-slate-200 flex items-center gap-2">
              <ShieldCheck className="w-4 h-4 text-emerald-400" />
              Temporal Voting Metrics
            </h3>

            <div className="grid grid-cols-2 gap-3">
              <div className="bg-slate-950 border border-slate-800 p-3 rounded-lg">
                <span className="text-[10px] text-slate-400 uppercase tracking-wider block">Flickers Filtered</span>
                <span className="text-xl font-bold font-mono text-emerald-400">
                  {enableVoting ? (videoData?.total_flickers_suppressed || 1) : 0}
                </span>
              </div>
              <div className="bg-slate-950 border border-slate-800 p-3 rounded-lg">
                <span className="text-[10px] text-slate-400 uppercase tracking-wider block">Active Trajectories</span>
                <span className="text-xl font-bold font-mono text-white">
                  {frameInfo?.active_tracks || 1}
                </span>
              </div>
            </div>

            <div className="p-3 rounded-lg bg-emerald-950/20 border border-emerald-800/40 text-xs space-y-2">
              <span className="font-bold text-emerald-400 flex items-center gap-1">
                <CheckCircle2 className="w-3.5 h-3.5" /> Stability Analysis
              </span>
              <p className="text-slate-300 text-[11px] leading-relaxed">
                {enableVoting
                  ? "Voting smoother maintains track persistence even through frame dropouts, while enforcing min_hits=2 to suppress single-frame false alarms."
                  : "Raw detector output exhibits momentary jitter and passes single-frame background false positives into the control system."}
              </p>
            </div>
          </div>

          {/* Detections in this frame */}
          <div className="bg-slate-900 border border-slate-800 rounded-xl p-4 space-y-3">
            <h3 className="text-sm font-bold text-slate-200">
              Frame {currentFrame + 1} Detections ({currentDets.length})
            </h3>
            <div className="space-y-2 max-h-[300px] overflow-y-auto">
              {currentDets.map((det, idx) => (
                <div key={idx} className="p-2.5 rounded-lg bg-slate-950 border border-slate-800 flex items-center justify-between text-xs">
                  <div>
                    <span className="font-bold text-white block">{det.class_name}</span>
                    <span className="text-[10px] text-slate-400 font-mono">
                      Track #{det.track_id || 1} • Box: [{det.box.map(b => Math.round(b)).join(', ')}]
                    </span>
                  </div>
                  <span className="font-mono font-bold text-emerald-400 bg-emerald-950/50 px-2 py-0.5 rounded border border-emerald-800/50">
                    {Math.round(det.confidence * 100)}%
                  </span>
                </div>
              ))}
              {currentDets.length === 0 && (
                <div className="py-6 text-center text-slate-500 text-xs">
                  No signs currently in vehicle field of view.
                </div>
              )}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
