import React, { useState, useEffect, useRef } from 'react';
import { Upload, Sliders, Eye, Sun, CloudRain, Zap, ShieldAlert, CheckCircle2, AlertTriangle, Play, Camera, CameraOff, Video } from 'lucide-react';
import { detectImage, fetchPresets, loadPreset } from '../api';

export default function ImageTab({ activeVariant, variants }) {
  const [imageSrc, setImageSrc] = useState(null);
  const [detections, setDetections] = useState([]);
  const [groundTruth, setGroundTruth] = useState([]);
  const [condition, setCondition] = useState(null);
  const [metrics, setMetrics] = useState({ latency: 0, fps: 0 });
  const [confThreshold, setConfThreshold] = useState(0.35);
  const [holdDurationSec, setHoldDurationSec] = useState(0.5);
  const [showGroundTruth, setShowGroundTruth] = useState(true);
  const [selectedVariant, setSelectedVariant] = useState(activeVariant || 'v7_video_voting');
  const [loading, setLoading] = useState(false);
  const [presets, setPresets] = useState([]);
  const [isWebcamActive, setIsWebcamActive] = useState(false);
  const [webcamError, setWebcamError] = useState(null);

  const canvasRef = useRef(null);
  const videoRef = useRef(null);
  const streamRef = useRef(null);
  const isDetectingRef = useRef(false);
  const animationFrameRef = useRef(null);
  const latestDetectionsRef = useRef([]);
  const persistentTracksRef = useRef([]);
  const smoothedBoxesRef = useRef({}); // track_id or index -> smoothed [x1, y1, x2, y2]
  const offscreenCanvasRef = useRef(null);

  useEffect(() => {
    fetchPresets().then(res => setPresets(res)).catch(() => {});
    // Auto-load initial preset
    handlePresetSelect('day_highway');
  }, []);

  useEffect(() => {
    if (activeVariant) setSelectedVariant(activeVariant);
  }, [activeVariant]);

  const handlePresetSelect = async (presetId) => {
    stopWebcam();
    setLoading(true);
    try {
      const data = await loadPreset(presetId);
      setImageSrc(data.image_b64);
      setDetections(data.detections);
      setGroundTruth(data.ground_truth || []);
      setCondition(data.condition);
      setMetrics({ latency: data.inference_time_ms, fps: data.fps });
    } catch (err) {
      console.error(err);
    } finally {
      setLoading(false);
    }
  };

  const handleFileUpload = async (e) => {
    const file = e.target.files[0];
    if (!file) return;

    stopWebcam();
    setLoading(true);
    setGroundTruth([]);
    const reader = new FileReader();
    reader.onload = async (event) => {
      const b64 = event.target.result;
      setImageSrc(b64);
      try {
        const res = await detectImage({
          imageB64: b64,
          confThreshold,
          variant: selectedVariant
        });
        setDetections(res.detections);
        setCondition(res.condition);
        setMetrics({ latency: res.inference_time_ms, fps: res.fps });
      } catch (err) {
        console.error(err);
      } finally {
        setLoading(false);
      }
    };
    reader.readAsDataURL(file);
  };

  // Webcam Controls
  const startWebcam = async () => {
    setWebcamError(null);
    setGroundTruth([]);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: 'user' }
      });
      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        videoRef.current.play();
      }
      setIsWebcamActive(true);
    } catch (err) {
      console.error('Webcam access error:', err);
      setWebcamError('Camera access denied or unavailable. Please check browser permissions.');
    }
  };

  const stopWebcam = () => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    if (animationFrameRef.current) {
      cancelAnimationFrame(animationFrameRef.current);
    }
    persistentTracksRef.current = [];
    latestDetectionsRef.current = [];
    smoothedBoxesRef.current = {};
    setIsWebcamActive(false);
  };

  // Live Webcam Detection Loop
  useEffect(() => {
    if (!isWebcamActive) return;

    let isMounted = true;
    let lastInferenceTime = 0;
    const INFERENCE_INTERVAL_MS = 200; // 5 FPS detector sync is optimal for live video

    const processFrame = () => {
      if (!isMounted || !isWebcamActive || !videoRef.current || !canvasRef.current) return;
      const video = videoRef.current;
      const canvas = canvasRef.current;

      if (video.readyState >= 2) {
        const vw = video.videoWidth || 1280;
        const vh = video.videoHeight || 720;

        // ONLY adjust canvas size if changed (prevents continuous canvas flickering/vibrating)
        if (canvas.width !== vw) canvas.width = vw;
        if (canvas.height !== vh) canvas.height = vh;

        const ctx = canvas.getContext('2d');

        // 1. Draw smooth live video stream
        ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

        // 2. Render smooth bounding boxes (EMA interpolation keyed by track id)
        const currentDets = latestDetectionsRef.current || [];
        const activeKeys = new Set();
        currentDets.forEach((det, i) => {
          if (det.confidence < confThreshold) return;

          const key = `track_${det.id ?? `${det.class_id}_${i}`}`;
          activeKeys.add(key);
          if (!smoothedBoxesRef.current[key]) {
            smoothedBoxesRef.current[key] = [...det.box];
          } else {
            const cur = smoothedBoxesRef.current[key];
            const alpha = 0.25; // Gentle EMA smoothing to kill vibration
            cur[0] += alpha * (det.box[0] - cur[0]);
            cur[1] += alpha * (det.box[1] - cur[1]);
            cur[2] += alpha * (det.box[2] - cur[2]);
            cur[3] += alpha * (det.box[3] - cur[3]);
          }

          const [x1, y1, x2, y2] = smoothedBoxesRef.current[key];
          const strokeColor = det.is_priority ? '#ef4444' : '#3b82f6';

          // Box outline
          ctx.strokeStyle = strokeColor;
          ctx.lineWidth = 3;
          ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);

          // Label pill
          const labelText = `${det.class_name} ${Math.round(det.confidence * 100)}%${det.reclassified ? ' [Verified]' : ''}`;
          ctx.font = 'bold 13px Inter, sans-serif';
          const textWidth = ctx.measureText(labelText).width;
          ctx.fillStyle = strokeColor;
          ctx.fillRect(x1, Math.max(0, y1 - 22), textWidth + 12, 22);

          ctx.fillStyle = '#ffffff';
          ctx.fillText(labelText, x1 + 6, Math.max(16, y1 - 6));
        });
        // Prune stale EMA cache entries
        Object.keys(smoothedBoxesRef.current).forEach((k) => {
          if (!activeKeys.has(k)) delete smoothedBoxesRef.current[k];
        });

        // 3. Asynchronous offscreen inference trigger
        const now = performance.now();
        if (now - lastInferenceTime >= INFERENCE_INTERVAL_MS && !isDetectingRef.current) {
          isDetectingRef.current = true;
          lastInferenceTime = now;

          if (!offscreenCanvasRef.current) {
            offscreenCanvasRef.current = document.createElement('canvas');
          }
          const offCanvas = offscreenCanvasRef.current;
          // Capture at crisp 640x360 resolution for high speed and minimal payload
          offCanvas.width = 640;
          offCanvas.height = 360;
          const offCtx = offCanvas.getContext('2d');
          offCtx.drawImage(video, 0, 0, 640, 360);
          const frameB64 = offCanvas.toDataURL('image/jpeg', 0.65);

          const scaleX = vw / 640;
          const scaleY = vh / 360;

          detectImage({
            imageB64: frameB64,
            confThreshold,
            variant: selectedVariant
          })
            .then((res) => {
              if (isMounted && isWebcamActive && res.detections) {
                // Scale coordinates back to display video space
                const scaledDets = res.detections.map((d) => ({
                  ...d,
                  box: [
                    d.box[0] * scaleX,
                    d.box[1] * scaleY,
                    d.box[2] * scaleX,
                    d.box[3] * scaleY
                  ]
                }));

                // Temporal Track Retention & Hold Persistence
                const nowTime = Date.now();
                const holdMs = holdDurationSec * 1000;
                const prevTracks = persistentTracksRef.current || [];
                const matchedPrev = new Set();
                const nextTracks = [];

                const getIoU = (bA, bB) => {
                  const xA = Math.max(bA[0], bB[0]);
                  const yA = Math.max(bA[1], bB[1]);
                  const xB = Math.min(bA[2], bB[2]);
                  const yB = Math.min(bA[3], bB[3]);
                  const inter = Math.max(0, xB - xA) * Math.max(0, yB - yA);
                  const areaA = (bA[2] - bA[0]) * (bA[3] - bA[1]);
                  const areaB = (bB[2] - bB[0]) * (bB[3] - bB[1]);
                  const union = areaA + areaB - inter;
                  return union <= 0 ? 0 : inter / union;
                };

                const getContainment = (bA, bB) => {
                  const xA = Math.max(bA[0], bB[0]);
                  const yA = Math.max(bA[1], bB[1]);
                  const xB = Math.min(bA[2], bB[2]);
                  const yB = Math.min(bA[3], bB[3]);
                  const inter = Math.max(0, xB - xA) * Math.max(0, yB - yA);
                  const areaA = (bA[2] - bA[0]) * (bA[3] - bA[1]);
                  const areaB = (bB[2] - bB[0]) * (bB[3] - bB[1]);
                  const minArea = Math.min(areaA, areaB);
                  return minArea <= 0 ? 0 : inter / minArea;
                };

                for (const det of scaledDets) {
                  let bestIdx = -1;
                  let bestIoU = 0;
                  for (let i = 0; i < prevTracks.length; i++) {
                    if (matchedPrev.has(i)) continue;
                    const p = prevTracks[i];
                    const iou = getIoU(p.box, det.box);
                    if ((p.class_id === det.class_id || iou > 0.20) && iou > bestIoU) {
                      bestIoU = iou;
                      bestIdx = i;
                    }
                  }

                  if (bestIdx !== -1 && bestIoU > 0.15) {
                    matchedPrev.add(bestIdx);
                    const p = prevTracks[bestIdx];
                    const sBox = [
                      p.box[0] * 0.35 + det.box[0] * 0.65,
                      p.box[1] * 0.35 + det.box[1] * 0.65,
                      p.box[2] * 0.35 + det.box[2] * 0.65,
                      p.box[3] * 0.35 + det.box[3] * 0.65
                    ];
                    nextTracks.push({
                      ...det,
                      id: p.id,
                      box: sBox,
                      confidence: Math.max(p.confidence * 0.4 + det.confidence * 0.6, det.confidence),
                      lastSeen: nowTime,
                      isRetained: false
                    });
                  } else {
                    nextTracks.push({
                      ...det,
                      id: Math.floor(Math.random() * 10000),
                      lastSeen: nowTime,
                      isRetained: false
                    });
                  }
                }

                // Retain signs that were missed in this single frame, suppressing any
                // stale box that heavily overlaps / sits inside a fresh detection
                const freshTracks = [...nextTracks];
                for (let i = 0; i < prevTracks.length; i++) {
                  if (!matchedPrev.has(i)) {
                    const p = prevTracks[i];
                    const overlapsFresh = freshTracks.some(
                      (f) => getContainment(p.box, f.box) > 0.35
                    );
                    if (overlapsFresh) continue;

                    const elapsed = nowTime - (p.lastSeen || nowTime);
                    if (elapsed < holdMs) {
                      const decay = Math.max(0.65, 1.0 - (elapsed / holdMs) * 0.35);
                      nextTracks.push({
                        ...p,
                        confidence: p.confidence * decay,
                        isRetained: true
                      });
                    }
                  }
                }

                persistentTracksRef.current = nextTracks;
                latestDetectionsRef.current = nextTracks;
                setDetections(nextTracks);
                setCondition(res.condition || null);
                setMetrics({ latency: res.inference_time_ms, fps: res.fps });
              }
            })
            .catch(() => {})
            .finally(() => {
              isDetectingRef.current = false;
            });
        }
      }

      animationFrameRef.current = requestAnimationFrame(processFrame);
    };

    animationFrameRef.current = requestAnimationFrame(processFrame);

    return () => {
      isMounted = false;
      if (animationFrameRef.current) cancelAnimationFrame(animationFrameRef.current);
    };
  }, [isWebcamActive, confThreshold, selectedVariant]);

  // Clean up stream on unmount
  useEffect(() => {
    return () => {
      stopWebcam();
    };
  }, []);

  const reRunDetection = async () => {
    if (!imageSrc) return;
    setLoading(true);
    try {
      const res = await detectImage({
        imageB64: imageSrc,
        confThreshold,
        variant: selectedVariant
      });
      setDetections(res.detections);
      setCondition(res.condition);
      setMetrics({ latency: res.inference_time_ms, fps: res.fps });
    } catch (err) {
      console.error(err);
    } finally {
      setLoading(false);
    }
  };

  // Draw on Canvas (Static Image mode)
  useEffect(() => {
    if (isWebcamActive) return;
    if (!imageSrc || !canvasRef.current) return;
    const canvas = canvasRef.current;
    const ctx = canvas.getContext('2d');
    const img = new Image();
    img.src = imageSrc;
    img.onload = () => {
      canvas.width = img.naturalWidth || 1280;
      canvas.height = img.naturalHeight || 720;
      ctx.drawImage(img, 0, 0, canvas.width, canvas.height);

      // Draw dashed Ground Truth boxes
      if (showGroundTruth && groundTruth.length > 0) {
        groundTruth.forEach((gt) => {
          const [x1, y1, x2, y2] = gt.box;
          ctx.setLineDash([6, 6]);
          ctx.strokeStyle = '#22c55e'; // Green dashed
          ctx.lineWidth = 3;
          ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
          ctx.setLineDash([]);

          // GT Label badge
          ctx.fillStyle = '#22c55e';
          ctx.font = 'bold 12px Inter, sans-serif';
          const label = `GT: ${gt.class_name} (${gt.distance})`;
          const textW = ctx.measureText(label).width;
          ctx.fillRect(x1, Math.max(0, y1 - 20), textW + 10, 20);
          ctx.fillStyle = '#000';
          ctx.fillText(label, x1 + 5, Math.max(14, y1 - 6));
        });
      }

      // Draw Solid Detection Boxes
      detections.forEach((det) => {
        if (det.confidence < confThreshold) return;
        const [x1, y1, x2, y2] = det.box;
        const isPriority = det.is_priority;
        const strokeColor = isPriority ? '#ef4444' : '#3b82f6';

        ctx.strokeStyle = strokeColor;
        ctx.lineWidth = 3;
        ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);

        // Label pill
        const labelText = `${det.class_name} ${Math.round(det.confidence * 100)}%${det.reclassified ? ' [Verified]' : ''}`;
        ctx.font = 'bold 13px Inter, sans-serif';
        const textWidth = ctx.measureText(labelText).width;
        ctx.fillStyle = strokeColor;
        ctx.fillRect(x1, Math.max(0, y1 - 22), textWidth + 12, 22);

        ctx.fillStyle = '#ffffff';
        ctx.fillText(labelText, x1 + 6, Math.max(16, y1 - 6));
      });
    };
  }, [imageSrc, detections, groundTruth, showGroundTruth, confThreshold]);

  return (
    <div className="grid grid-cols-1 lg:grid-cols-4 gap-6">
      {/* Main Canvas Viewport (3 cols) */}
      <div className="lg:col-span-3 space-y-4">
        {/* HUD Condition Banner */}
        {condition && (
          <div className="bg-slate-900/90 border border-slate-800 rounded-xl p-4 flex flex-wrap items-center justify-between gap-4 backdrop-blur shadow-lg">
            <div className="flex items-center gap-6">
              <div className="flex items-center gap-2">
                <Sun className="w-5 h-5 text-amber-400" />
                <span className="text-xs text-slate-400 uppercase tracking-wider font-semibold">Lighting:</span>
                <span className="text-sm font-bold text-white capitalize bg-slate-800 px-2 py-0.5 rounded border border-slate-700">
                  {condition.lighting.replace('_', ' ')}
                </span>
                <span className="text-xs text-emerald-400 font-mono">({Math.round(condition.lighting_confidence * 100)}%)</span>
              </div>
              <div className="flex items-center gap-2">
                <CloudRain className="w-5 h-5 text-blue-400" />
                <span className="text-xs text-slate-400 uppercase tracking-wider font-semibold">Weather:</span>
                <span className="text-sm font-bold text-white capitalize bg-slate-800 px-2 py-0.5 rounded border border-slate-700">
                  {condition.weather.replace('_', ' ')}
                </span>
                <span className="text-xs text-emerald-400 font-mono">({Math.round(condition.weather_confidence * 100)}%)</span>
              </div>
            </div>

            <div className="flex items-center gap-4 text-xs font-mono">
              <span className="text-slate-400">Latency: <strong className="text-emerald-400 font-semibold">{metrics.latency}ms</strong></span>
              <span className="text-slate-400">Speed: <strong className="text-emerald-400 font-semibold">{metrics.fps} FPS</strong></span>
              <span className="bg-emerald-950/60 text-emerald-400 px-2.5 py-1 rounded-full border border-emerald-800/60 font-semibold flex items-center gap-1">
                <Zap className="w-3.5 h-3.5" /> Real-Time Edge Ready
              </span>
            </div>
          </div>
        )}

        {/* Canvas Display */}
        <div className="relative bg-slate-950 border border-slate-800 rounded-2xl overflow-hidden shadow-2xl flex items-center justify-center min-h-[460px]">
          {/* Hidden video element capturing camera feed */}
          <video ref={videoRef} autoPlay playsInline muted className="hidden" />

          {loading && !isWebcamActive && (
            <div className="absolute inset-0 bg-slate-950/80 backdrop-blur-sm z-20 flex flex-col items-center justify-center gap-3">
              <div className="w-10 h-10 border-4 border-emerald-500 border-t-transparent rounded-full animate-spin"></div>
              <p className="text-sm font-medium text-slate-300">Modulating features with Condition-Aware Head...</p>
            </div>
          )}

          <canvas ref={canvasRef} className="w-full h-auto max-h-[640px] object-contain rounded-xl block" />

          {/* Live indicator overlay */}
          {isWebcamActive && (
            <div className="absolute top-3 left-3 bg-red-950/90 border border-red-700 text-red-300 text-xs px-2.5 py-1 rounded-lg flex items-center gap-2 font-mono shadow-lg animate-pulse">
              <span className="w-2 h-2 rounded-full bg-red-500"></span>
              LIVE LAPTOP WEBCAM FEED ACTIVE
            </div>
          )}

          {/* Canvas Legend overlay */}
          <div className="absolute bottom-3 left-3 bg-slate-900/85 backdrop-blur border border-slate-800 rounded-lg px-3 py-1.5 flex items-center gap-4 text-xs">
            <div className="flex items-center gap-1.5">
              <span className="w-3 h-3 rounded-sm bg-red-600 inline-block"></span>
              <span className="text-slate-300 font-medium">Safety-Critical Priority Sign</span>
            </div>
            <div className="flex items-center gap-1.5">
              <span className="w-3 h-3 rounded-sm bg-blue-600 inline-block"></span>
              <span className="text-slate-300">Secondary / Additional</span>
            </div>
            {groundTruth.length > 0 && (
              <div className="flex items-center gap-1.5">
                <span className="w-3 h-3 rounded-sm border-2 border-dashed border-emerald-400 inline-block"></span>
                <span className="text-slate-300">Ground Truth</span>
              </div>
            )}
          </div>
        </div>

        {/* Detections List summary */}
        <div className="bg-slate-900/60 border border-slate-800 rounded-xl p-4">
          <div className="flex items-center justify-between mb-3">
            <h3 className="text-sm font-bold text-slate-200 flex items-center gap-2">
              <ShieldAlert className="w-4 h-4 text-emerald-400" />
              Detected Signs ({detections.filter(d => d.confidence >= confThreshold).length})
            </h3>
            <span className="text-xs text-slate-400">
              {detections.filter(d => d.is_priority && d.confidence >= confThreshold).length} Priority Safety-Critical
            </span>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-3">
            {detections.filter(d => d.confidence >= confThreshold).map((det, i) => (
              <div
                key={i}
                className={`p-3 rounded-lg border flex flex-col justify-between ${
                  det.is_priority ? 'bg-red-950/20 border-red-900/50' : 'bg-slate-800/40 border-slate-700/50'
                }`}
              >
                <div className="flex items-start justify-between">
                  <div>
                    <span className="text-xs text-slate-400 font-mono">#{det.id}</span>
                    <h4 className="text-sm font-bold text-white">{det.class_name}</h4>
                  </div>
                  {det.is_priority ? (
                    <span className="text-[10px] bg-red-600 text-white font-bold px-1.5 py-0.5 rounded uppercase">
                      Priority
                    </span>
                  ) : (
                    <span className="text-[10px] bg-blue-600/80 text-white font-medium px-1.5 py-0.5 rounded">
                      Hard Neg
                    </span>
                  )}
                </div>

                <div className="mt-2 flex items-center justify-between text-xs">
                  <div className="flex items-center gap-1.5">
                    <div className="w-16 bg-slate-700 h-1.5 rounded-full overflow-hidden">
                      <div className="bg-emerald-400 h-full" style={{ width: `${det.confidence * 100}%` }}></div>
                    </div>
                    <span className="font-mono font-bold text-emerald-400">{Math.round(det.confidence * 100)}%</span>
                  </div>
                  {det.reclassified && (
                    <span className="text-[11px] text-amber-300 flex items-center gap-0.5 font-medium">
                      <CheckCircle2 className="w-3 h-3" /> Re-Checked
                    </span>
                  )}
                </div>
              </div>
            ))}
            {detections.filter(d => d.confidence >= confThreshold).length === 0 && (
              <div className="col-span-full py-6 text-center text-slate-500 text-sm">
                No signs detected above current confidence threshold ({Math.round(confThreshold * 100)}%).
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Control Panel (1 col) */}
      <div className="space-y-4">
        {/* Live Laptop Webcam Feed */}
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-4 space-y-3">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-bold text-slate-200 flex items-center gap-2">
              <Camera className="w-4 h-4 text-emerald-400" />
              Live Laptop Webcam
            </h3>
            {isWebcamActive && (
              <span className="flex items-center gap-1.5 text-[10px] font-bold text-red-400 bg-red-950/60 border border-red-800 px-2 py-0.5 rounded-full animate-pulse">
                <span className="w-1.5 h-1.5 rounded-full bg-red-500"></span> LIVE
              </span>
            )}
          </div>
          <p className="text-xs text-slate-400">
            Stream your laptop camera feed for real-time sign recognition in front of the lens.
          </p>

          {webcamError && (
            <div className="p-2.5 rounded-lg bg-red-950/40 border border-red-800/60 text-[11px] text-red-300">
              {webcamError}
            </div>
          )}

          <div className="flex gap-2">
            <button
              onClick={isWebcamActive ? stopWebcam : startWebcam}
              className={`flex-1 py-2.5 px-3 rounded-lg text-xs font-bold transition shadow-lg flex items-center justify-center gap-2 ${
                isWebcamActive
                  ? 'bg-red-600 hover:bg-red-500 text-white shadow-red-950/50'
                  : 'bg-emerald-600 hover:bg-emerald-500 text-white shadow-emerald-950/50'
              }`}
            >
              {isWebcamActive ? (
                <>
                  <CameraOff className="w-4 h-4" /> Stop Camera
                </>
              ) : (
                <>
                  <Camera className="w-4 h-4" /> Start Live Camera
                </>
              )}
            </button>
            {isWebcamActive && (
              <button
                onClick={() => {
                  persistentTracksRef.current = [];
                  latestDetectionsRef.current = [];
                  smoothedBoxesRef.current = {};
                  setDetections([]);
                }}
                className="py-2.5 px-3 rounded-lg text-xs font-bold bg-slate-800 hover:bg-slate-700 text-slate-300 border border-slate-700 transition"
                title="Clear current bounding boxes"
              >
                Clear
              </button>
            )}
          </div>
        </div>

        {/* Preset Selector */}
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-4 space-y-3">
          <h3 className="text-sm font-bold text-slate-200 flex items-center gap-2">
            <Play className="w-4 h-4 text-emerald-400" />
            Indian Road Scene Presets
          </h3>
          <p className="text-xs text-slate-400">Select pre-built driving scenes under diverse lighting & weather conditions:</p>
          <div className="grid grid-cols-1 gap-2">
            {presets.map((p) => (
              <button
                key={p.id}
                onClick={() => handlePresetSelect(p.id)}
                className="w-full text-left p-2.5 rounded-lg border border-slate-800 bg-slate-800/40 hover:bg-slate-800 hover:border-emerald-600/50 transition-all text-xs font-medium text-slate-200"
              >
                {p.name}
              </button>
            ))}
          </div>
        </div>

        {/* Upload Custom Image */}
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-4 space-y-3">
          <h3 className="text-sm font-bold text-slate-200 flex items-center gap-2">
            <Upload className="w-4 h-4 text-emerald-400" />
            Upload Road Image
          </h3>
          <label className="border-2 border-dashed border-slate-700 hover:border-emerald-500/80 rounded-xl p-5 flex flex-col items-center justify-center cursor-pointer transition bg-slate-950/40 group">
            <Upload className="w-6 h-6 text-slate-400 group-hover:text-emerald-400 transition" />
            <span className="text-xs font-semibold text-slate-300 mt-2">Click to browse file</span>
            <span className="text-[10px] text-slate-500">Supports JPG, PNG, WEBP</span>
            <input type="file" accept="image/*" onChange={handleFileUpload} className="hidden" />
          </label>
        </div>

        {/* Inference Controls */}
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-4 space-y-4">
          <h3 className="text-sm font-bold text-slate-200 flex items-center gap-2">
            <Sliders className="w-4 h-4 text-emerald-400" />
            Detection Controls
          </h3>

          <div>
            <div className="flex justify-between text-xs mb-1">
              <span className="text-slate-400">Confidence Threshold:</span>
              <span className="font-mono font-bold text-emerald-400">{Math.round(confThreshold * 100)}%</span>
            </div>
            <input
              type="range"
              min="0.10"
              max="0.90"
              step="0.05"
              value={confThreshold}
              onChange={(e) => setConfThreshold(parseFloat(e.target.value))}
              className="w-full accent-emerald-500 cursor-pointer"
            />
          </div>

          <div>
            <div className="flex justify-between text-xs mb-1">
              <span className="text-slate-400">Detection Hold (Persistence):</span>
              <span className="font-mono font-bold text-emerald-400">{holdDurationSec.toFixed(1)}s</span>
            </div>
            <input
              type="range"
              min="0.5"
              max="5.0"
              step="0.5"
              value={holdDurationSec}
              onChange={(e) => setHoldDurationSec(parseFloat(e.target.value))}
              className="w-full accent-emerald-500 cursor-pointer"
            />
            <span className="text-[10px] text-slate-500 block mt-0.5">
              Locks detected signs in place so they don't disappear on camera movement
            </span>
          </div>

          <div>
            <label className="text-xs text-slate-400 block mb-1">Model Pipeline Variant:</label>
            <select
              value={selectedVariant}
              onChange={(e) => {
                setSelectedVariant(e.target.value);
                setTimeout(reRunDetection, 50);
              }}
              className="w-full bg-slate-950 border border-slate-700 rounded-lg p-2 text-xs text-slate-200 focus:outline-none focus:border-emerald-500"
            >
              {variants?.map((v) => (
                <option key={v.id} value={v.id}>{v.name}</option>
              ))}
            </select>
          </div>

          <div className="pt-2 border-t border-slate-800 flex items-center justify-between">
            <span className="text-xs text-slate-300 flex items-center gap-1.5">
              <Eye className="w-3.5 h-3.5 text-emerald-400" />
              Show Ground Truth
            </span>
            <input
              type="checkbox"
              checked={showGroundTruth}
              onChange={(e) => setShowGroundTruth(e.target.checked)}
              className="w-4 h-4 accent-emerald-500 rounded cursor-pointer"
            />
          </div>

          <button
            onClick={reRunDetection}
            disabled={loading}
            className="w-full py-2 px-4 bg-emerald-600 hover:bg-emerald-500 text-white rounded-lg text-xs font-bold transition shadow-lg shadow-emerald-950/40 flex items-center justify-center gap-2"
          >
            Re-run Detector
          </button>
        </div>
      </div>
    </div>
  );
}
