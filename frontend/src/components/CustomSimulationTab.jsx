import React, { useState, useEffect, useRef } from 'react';
import { Camera, Upload, Layers, Play, Square, RefreshCw, Sun, CloudRain, FolderOpen, Video, ShieldCheck } from 'lucide-react';
import { fetchDatasetSamples, runCustomSimulation } from '../api';

const LIGHTING_OPTIONS = [
  { id: 'daylight', label: 'Daylight (Clear)' },
  { id: 'cloudy', label: 'Cloudy / Overcast' },
  { id: 'evening', label: 'Evening (Sunset)' },
  { id: 'night', label: 'Night (Dark Road)' },
  { id: 'headlight_glare', label: 'Headlight Glare' },
  { id: 'backlighting', label: 'Backlighting (Sun Glare)' }
];

const WEATHER_OPTIONS = [
  { id: 'clear', label: 'Clear Weather' },
  { id: 'rain', label: 'Heavy Rain Streaks' },
  { id: 'fog', label: 'Dense Fog / Haze' },
  { id: 'wet_road', label: 'Wet Asphalt Reflection' }
];

export default function CustomSimulationTab({ activeVariant }) {
  const [sourceType, setSourceType] = useState('dataset'); // 'dataset', 'upload', 'webcam'
  const [samples, setSamples] = useState([]);
  const [selectedSampleIdx, setSelectedSampleIdx] = useState(0);
  const [lighting, setLighting] = useState('daylight');
  const [weather, setWeather] = useState('clear');
  const [confThreshold, setConfThreshold] = useState(0.25);
  const [loading, setLoading] = useState(false);
  const [simResult, setSimResult] = useState(null);
  const [uploadedImageB64, setUploadedImageB64] = useState(null);

  // Webcam state
  const [isCameraActive, setIsCameraActive] = useState(false);
  const videoRef = useRef(null);
  const webcamStreamRef = useRef(null);
  const canvasRef = useRef(null);
  const loopActiveRef = useRef(false);

  // Load dataset samples
  useEffect(() => {
    fetchDatasetSamples()
      .then((data) => {
        if (data?.samples) {
          setSamples(data.samples);
        }
      })
      .catch((err) => console.error('Failed to load dataset samples:', err));
  }, []);

  // Run simulation
  const executeSimulation = async (customImageB64 = null) => {
    setLoading(true);
    try {
      const activeImg = customImageB64 || (sourceType === 'upload' ? uploadedImageB64 : null);
      const payload = {
        lighting,
        weather,
        conf_threshold: confThreshold,
        sample_index: sourceType === 'dataset' ? selectedSampleIdx : null,
        image_b64: activeImg
      };
      const res = await runCustomSimulation(payload);
      setSimResult(res);
      drawBoundingBoxes(res);
    } catch (err) {
      console.error('Custom simulation error:', err);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    if (sourceType === 'dataset' && samples.length > 0) {
      executeSimulation();
    } else if (sourceType === 'upload' && uploadedImageB64) {
      executeSimulation(uploadedImageB64);
    }
  }, [selectedSampleIdx, lighting, weather, confThreshold, sourceType]);

  // Handle uploaded image
  const handleFileUpload = (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = (evt) => {
      const b64 = evt.target.result;
      setUploadedImageB64(b64);
      executeSimulation(b64);
    };
    reader.readAsDataURL(file);
  };

  // Live Camera handlers
  const startCamera = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: 640, height: 480 }
      });
      webcamStreamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        videoRef.current.play();
      }
      setIsCameraActive(true);
      loopActiveRef.current = true;
      runWebcamSimulationLoop();
    } catch (err) {
      console.error('Camera access failed:', err);
      alert('Unable to access webcam.');
    }
  };

  const stopCamera = () => {
    loopActiveRef.current = false;
    setIsCameraActive(false);
    if (webcamStreamRef.current) {
      webcamStreamRef.current.getTracks().forEach((track) => track.stop());
      webcamStreamRef.current = null;
    }
  };

  const runWebcamSimulationLoop = async () => {
    if (!loopActiveRef.current || !videoRef.current) return;
    const v = videoRef.current;
    if (v.readyState === 4) {
      const offCanvas = document.createElement('canvas');
      offCanvas.width = 640;
      offCanvas.height = 480;
      const ctx = offCanvas.getContext('2d');
      ctx.drawImage(v, 0, 0, 640, 480);
      const b64 = offCanvas.toDataURL('image/jpeg', 0.80);

      try {
        const res = await runCustomSimulation({
          lighting,
          weather,
          conf_threshold: confThreshold,
          image_b64: b64
        });
        setSimResult(res);
        drawBoundingBoxes(res);
      } catch (e) {
        console.error('Live simulation frame error:', e);
      }
    }

    if (loopActiveRef.current) {
      setTimeout(runWebcamSimulationLoop, 250);
    }
  };

  const drawBoundingBoxes = (data) => {
    if (!data?.image_b64) return;
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    const img = new Image();
    img.src = data.image_b64;
    img.onload = () => {
      canvas.width = img.naturalWidth || 1280;
      canvas.height = img.naturalHeight || 720;
      ctx.drawImage(img, 0, 0, canvas.width, canvas.height);

      (data.detections || []).forEach((det) => {
        const [x1, y1, x2, y2] = det.box;
        const w = x2 - x1;
        const h = y2 - y1;

        const color = det.is_priority ? '#ef4444' : '#38bdf8';
        ctx.strokeStyle = color;
        ctx.lineWidth = 3;
        ctx.strokeRect(x1, y1, w, h);

        const label = `${det.class_name} ${(det.confidence * 100).toFixed(0)}%`;
        ctx.font = 'bold 14px sans-serif';
        const textWidth = ctx.measureText(label).width;
        ctx.fillStyle = color;
        ctx.fillRect(x1, Math.max(0, y1 - 24), textWidth + 14, 24);

        ctx.fillStyle = '#ffffff';
        ctx.fillText(label, x1 + 7, Math.max(17, y1 - 7));
      });
    };
  };

  return (
    <div className="space-y-6">
      {/* Top Banner */}
      <div className="bg-slate-900/90 border border-slate-800 rounded-xl p-5 shadow-xl">
        <div className="flex items-center gap-2">
          <Layers className="w-5 h-5 text-emerald-400" />
          <h2 className="text-lg font-bold text-white tracking-tight">
            Custom Real Dataset & Condition Simulation
          </h2>
          <span className="bg-emerald-950 text-emerald-300 text-xs px-2.5 py-0.5 rounded-full border border-emerald-800">
            Active Neural Model
          </span>
        </div>
        <p className="text-xs text-slate-400 mt-1">
          Test trained YOLO weights against environmental shaders (fog, rain, night, glare) applied to <strong>Dataset Samples</strong>, <strong>System Images</strong>, or <strong>Live Webcam</strong>.
        </p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Main Viewport */}
        <div className="lg:col-span-2 space-y-4">
          <div className="relative bg-slate-950 border border-slate-800 rounded-xl overflow-hidden min-h-[460px] flex items-center justify-center shadow-2xl">
            {loading && (
              <div className="absolute inset-0 bg-slate-950/70 backdrop-blur-sm z-20 flex items-center justify-center gap-2 text-emerald-400 font-mono text-sm">
                <RefreshCw className="w-5 h-5 animate-spin" />
                Rendering Condition Shader & Running Inference...
              </div>
            )}

            {sourceType === 'webcam' && (
              <video ref={videoRef} className="hidden" playsInline muted />
            )}

            <canvas ref={canvasRef} className="max-w-full h-auto object-contain" />

            {!simResult && !loading && (
              <div className="text-center p-8 text-slate-500 font-mono text-xs">
                Select an environmental condition or image to generate simulation.
              </div>
            )}
          </div>

          {/* Diagnostics Bar */}
          {simResult && (
            <div className="bg-slate-900/80 border border-slate-800 rounded-xl p-4 flex flex-wrap items-center justify-between gap-4 text-xs font-mono">
              <div className="flex items-center gap-3">
                <ShieldCheck className="w-4 h-4 text-emerald-400" />
                <span className="text-slate-300">
                  Detections: <strong className="text-emerald-400 font-bold">{simResult.detections?.length || 0}</strong> signs
                </span>
                <span className="text-slate-500">|</span>
                <span className="text-slate-400">
                  Estimated Lighting: <strong className="text-amber-400">{simResult.condition_estimate?.lighting}</strong>
                </span>
                <span className="text-slate-500">|</span>
                <span className="text-slate-400">
                  Weather: <strong className="text-blue-400">{simResult.condition_estimate?.weather}</strong>
                </span>
              </div>
              <div className="flex items-center gap-3 text-slate-400">
                <span>Inference: <strong className="text-white">{simResult.inference_time_ms}ms</strong></span>
                <span>FPS: <strong className="text-emerald-400">{simResult.fps}</strong></span>
              </div>
            </div>
          )}
        </div>

        {/* Right Controls Panel */}
        <div className="space-y-5">
          {/* 1. SELECT INPUT SOURCE (Dataset vs System Image vs Live Cam) */}
          <div className="bg-slate-900/80 border border-slate-800 rounded-xl p-4 space-y-3">
            <h3 className="text-xs font-bold uppercase tracking-wider text-slate-300 flex items-center gap-2">
              <FolderOpen className="w-4 h-4 text-emerald-400" />
              1. Choose Input Source
            </h3>
            <div className="grid grid-cols-3 gap-2">
              <button
                onClick={() => { stopCamera(); setSourceType('dataset'); }}
                className={`py-2 px-2 text-xs font-bold rounded-lg border text-center transition flex flex-col items-center gap-1 ${
                  sourceType === 'dataset'
                    ? 'bg-emerald-600 border-emerald-500 text-white shadow-md shadow-emerald-950/50'
                    : 'bg-slate-950 border-slate-800 text-slate-400 hover:text-white'
                }`}
              >
                <Layers className="w-4 h-4" />
                Dataset
              </button>

              <button
                onClick={() => { stopCamera(); setSourceType('upload'); }}
                className={`py-2 px-2 text-xs font-bold rounded-lg border text-center transition flex flex-col items-center gap-1 ${
                  sourceType === 'upload'
                    ? 'bg-emerald-600 border-emerald-500 text-white shadow-md shadow-emerald-950/50'
                    : 'bg-slate-950 border-slate-800 text-slate-400 hover:text-white'
                }`}
              >
                <Upload className="w-4 h-4" />
                System File
              </button>

              <button
                onClick={() => { setSourceType('webcam'); }}
                className={`py-2 px-2 text-xs font-bold rounded-lg border text-center transition flex flex-col items-center gap-1 ${
                  sourceType === 'webcam'
                    ? 'bg-emerald-600 border-emerald-500 text-white shadow-md shadow-emerald-950/50'
                    : 'bg-slate-950 border-slate-800 text-slate-400 hover:text-white'
                }`}
              >
                <Camera className="w-4 h-4" />
                Live Cam
              </button>
            </div>
          </div>

          {/* 2. SOURCE CONTENT PICKER */}
          {sourceType === 'dataset' && (
            <div className="bg-slate-900/80 border border-slate-800 rounded-xl p-4 space-y-3">
              <div className="flex items-center justify-between">
                <h3 className="text-xs font-bold uppercase tracking-wider text-slate-400">
                  Select Dataset Sample
                </h3>
                <span className="text-[10px] text-emerald-400 bg-emerald-950/80 px-2 py-0.5 rounded border border-emerald-800">
                  {samples.length} Available
                </span>
              </div>
              <div className="max-h-48 overflow-y-auto space-y-1.5 pr-1">
                {samples.map((s, idx) => (
                  <button
                    key={s.filename}
                    onClick={() => setSelectedSampleIdx(idx)}
                    className={`w-full text-left px-3 py-2 rounded-lg text-xs font-mono flex items-center justify-between border transition ${
                      selectedSampleIdx === idx
                        ? 'bg-emerald-950/70 border-emerald-600 text-emerald-300 font-semibold'
                        : 'bg-slate-950/60 border-slate-800/80 text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    <span className="truncate">{s.name}</span>
                    <span className="text-[10px] text-slate-500 ml-2">#{idx + 1}</span>
                  </button>
                ))}
              </div>
            </div>
          )}

          {sourceType === 'upload' && (
            <div className="bg-slate-900/80 border border-slate-800 rounded-xl p-4 space-y-3">
              <h3 className="text-xs font-bold uppercase tracking-wider text-slate-400">
                Choose Image from System
              </h3>
              <label className="border-2 border-dashed border-slate-700 hover:border-emerald-500 rounded-xl p-5 flex flex-col items-center justify-center cursor-pointer transition bg-slate-950/50">
                <Upload className="w-7 h-7 text-emerald-400 mb-2" />
                <span className="text-xs text-slate-200 font-semibold">Browse from your computer</span>
                <span className="text-[11px] text-slate-500 mt-1">PNG, JPG, JPEG, WEBP</span>
                <input type="file" accept="image/*" onChange={handleFileUpload} className="hidden" />
              </label>
              {uploadedImageB64 && (
                <div className="text-[11px] text-emerald-400 font-mono flex items-center gap-1.5">
                  ✓ Image loaded and ready for condition testing
                </div>
              )}
            </div>
          )}

          {sourceType === 'webcam' && (
            <div className="bg-slate-900/80 border border-slate-800 rounded-xl p-4 space-y-3">
              <h3 className="text-xs font-bold uppercase tracking-wider text-slate-400">
                Live Camera Simulation Feed
              </h3>
              <p className="text-xs text-slate-400">
                Tests your webcam feed through simulated atmospheric effects (rain, fog, night glare).
              </p>
              {!isCameraActive ? (
                <button
                  onClick={startCamera}
                  className="w-full py-2.5 bg-emerald-600 hover:bg-emerald-500 text-white rounded-lg text-xs font-bold flex items-center justify-center gap-2 shadow-lg shadow-emerald-950/50 transition"
                >
                  <Play className="w-4 h-4" /> Start Live Camera Simulation
                </button>
              ) : (
                <button
                  onClick={stopCamera}
                  className="w-full py-2.5 bg-red-600 hover:bg-red-500 text-white rounded-lg text-xs font-bold flex items-center justify-center gap-2 shadow-lg shadow-red-950/50 transition"
                >
                  <Square className="w-4 h-4" /> Stop Camera
                </button>
              )}
            </div>
          )}

          {/* 3. SIMULATION CONDITIONS */}
          <div className="bg-slate-900/80 border border-slate-800 rounded-xl p-4 space-y-4">
            <h3 className="text-xs font-bold uppercase tracking-wider text-slate-400 flex items-center gap-2">
              <Sun className="w-4 h-4 text-amber-400" />
              Simulated Lighting Condition
            </h3>
            <div className="grid grid-cols-2 gap-2">
              {LIGHTING_OPTIONS.map((opt) => (
                <button
                  key={opt.id}
                  onClick={() => setLighting(opt.id)}
                  className={`px-3 py-2 text-xs rounded-lg border font-medium text-left transition ${
                    lighting === opt.id
                      ? 'bg-amber-500/20 border-amber-500/50 text-amber-300 font-semibold'
                      : 'bg-slate-950/60 border-slate-800 text-slate-400 hover:text-slate-200'
                  }`}
                >
                  {opt.label}
                </button>
              ))}
            </div>

            <h3 className="text-xs font-bold uppercase tracking-wider text-slate-400 flex items-center gap-2 pt-1">
              <CloudRain className="w-4 h-4 text-blue-400" />
              Simulated Weather Condition
            </h3>
            <div className="grid grid-cols-2 gap-2">
              {WEATHER_OPTIONS.map((opt) => (
                <button
                  key={opt.id}
                  onClick={() => setWeather(opt.id)}
                  className={`px-3 py-2 text-xs rounded-lg border font-medium text-left transition ${
                    weather === opt.id
                      ? 'bg-blue-500/20 border-blue-500/50 text-blue-300 font-semibold'
                      : 'bg-slate-950/60 border-slate-800 text-slate-400 hover:text-slate-200'
                  }`}
                >
                  {opt.label}
                </button>
              ))}
            </div>

            {/* Confidence Threshold */}
            <div className="pt-1">
              <div className="flex justify-between text-xs text-slate-400 mb-1.5">
                <span>Confidence Threshold</span>
                <span className="font-mono text-emerald-400">{(confThreshold * 100).toFixed(0)}%</span>
              </div>
              <input
                type="range"
                min="0.10"
                max="0.85"
                step="0.05"
                value={confThreshold}
                onChange={(e) => setConfThreshold(parseFloat(e.target.value))}
                className="w-full accent-emerald-500 bg-slate-800 h-1.5 rounded-lg cursor-pointer"
              />
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
