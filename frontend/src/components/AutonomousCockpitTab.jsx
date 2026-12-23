import React, { useState, useEffect, useRef } from 'react';
import { 
  Car, Volume2, VolumeX, Mic, MicOff, Gauge, Compass, 
  ShieldAlert, Radio, AlertOctagon, Zap, Play, Square,
  Eye, RefreshCw, Sliders, ChevronRight
} from 'lucide-react';
import { runCustomSimulation } from '../api';

const SIGN_VEHICLE_ACTIONS = {
  'Stop': {
    action: 'EMERGENCY BRAKE / FULL STOP',
    targetSpeed: 0,
    brakePercent: 100,
    throttlePercent: 0,
    voice: 'Stop sign ahead. Applying regenerative braking to a full stop.',
    color: '#ef4444',
    icon: '🛑'
  },
  'Give Way': {
    action: 'DECELERATING & YIELDING',
    targetSpeed: 20,
    brakePercent: 45,
    throttlePercent: 15,
    voice: 'Give Way sign detected. Slowing down to yield to oncoming traffic.',
    color: '#f97316',
    icon: '🔻'
  },
  'No Entry': {
    action: 'REROUTING / ABORTING ENTRY',
    targetSpeed: 0,
    brakePercent: 100,
    throttlePercent: 0,
    voice: 'Warning! No Entry sign detected. Prohibited route, aborting path.',
    color: '#dc2626',
    icon: '⛔'
  },
  'Speed Limit 50': {
    action: 'ADAPTIVE CRUISE 50 KM/H',
    targetSpeed: 50,
    brakePercent: 25,
    throttlePercent: 40,
    voice: 'Speed limit 50 detected. Adaptive cruise control locked at 50 kilometers per hour.',
    color: '#eab308',
    icon: '🚸'
  },
  'Pedestrian Crossing': {
    action: 'PEDESTRIAN SCAN / CAUTION SPEED',
    targetSpeed: 25,
    brakePercent: 60,
    throttlePercent: 10,
    voice: 'Pedestrian crossing detected. Scanning crosswalk, reducing speed to 25 km/h.',
    color: '#3b82f6',
    icon: '🚶'
  },
  'School Ahead': {
    action: 'SCHOOL ZONE SPEED REDUCTION',
    targetSpeed: 30,
    brakePercent: 50,
    throttlePercent: 20,
    voice: 'School zone ahead. Caution active, speed lowered to 30 km/h.',
    color: '#8b5cf6',
    icon: '🏫'
  },
  'Speed Breaker': {
    action: 'SUSPENSION DAMPING / SPEED BREAKER CRAWL',
    targetSpeed: 15,
    brakePercent: 75,
    throttlePercent: 10,
    voice: 'Speed breaker 20 meters ahead. Softening active suspension dampers.',
    color: '#ec4899',
    icon: '〰️'
  },
  'Hairpin Bend': {
    action: 'STEERING ANGLE ADJUST / GHAT STABILITY',
    targetSpeed: 20,
    brakePercent: 65,
    throttlePercent: 15,
    voice: 'Sharp hairpin bend ahead. Adjusting steering vector and electronic stability control.',
    color: '#14b8a6',
    icon: '↩️'
  }
};

export default function AutonomousCockpitTab() {
  const [autopilotState, setAutopilotState] = useState('ENGAGED'); // 'ENGAGED', 'MANUAL'
  const [currentSpeed, setCurrentSpeed] = useState(65);
  const [targetSpeed, setTargetSpeed] = useState(65);
  const [throttle, setThrottle] = useState(60);
  const [brake, setBrake] = useState(0);
  const [steeringAngle, setSteeringAngle] = useState(0);

  // Audio & Voice control
  const [voiceEnabled, setVoiceEnabled] = useState(true);
  const [voiceLog, setVoiceLog] = useState([
    { time: 'Cockpit Boot', text: 'ADAS Autopilot Level 3 initialized. Speech telemetry online.' }
  ]);
  const lastSpokenRef = useRef('');
  const lastSpeakTimeRef = useRef(0);

  // Voice Command Input
  const [isListening, setIsListening] = useState(false);
  const [voiceCmdTranscript, setVoiceCmdTranscript] = useState('');
  const recognitionRef = useRef(null);

  // Video / Live Cam state
  const [sourceType, setSourceType] = useState('webcam'); // 'webcam', 'upload'
  const [isCameraActive, setIsCameraActive] = useState(false);
  const [uploadedImageB64, setUploadedImageB64] = useState(null);
  const [uploadedFileName, setUploadedFileName] = useState('');
  const [activeDetections, setActiveDetections] = useState([]);
  const [telemetryCondition, setTelemetryCondition] = useState({ lighting: 'daylight', weather: 'clear' });
  const [currentAction, setCurrentAction] = useState({
    action: 'CRUISING AT SET SPEED',
    color: '#10b981',
    icon: '🚘'
  });

  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const loopActiveRef = useRef(false);
  const webcamStreamRef = useRef(null);
  const fileInputRef = useRef(null);

  // Speech synthesizer
  const speakAlert = (text) => {
    if (!voiceEnabled || !window.speechSynthesis) return;
    const now = Date.now();
    // Throttle duplicate audio to avoid repeating every frame
    if (text === lastSpokenRef.current && (now - lastSpeakTimeRef.current) < 5000) {
      return;
    }
    lastSpokenRef.current = text;
    lastSpeakTimeRef.current = now;

    window.speechSynthesis.cancel(); // Cancel any existing speech
    const utterance = new SpeechSynthesisUtterance(text);
    utterance.rate = 1.05;
    utterance.pitch = 0.95;
    window.speechSynthesis.speak(utterance);

    setVoiceLog((prev) => [
      { time: new Date().toLocaleTimeString(), text },
      ...prev.slice(0, 7)
    ]);
  };

  // ── Voice Command Engine (SpeechRecognition API) ────────────────────────────
  const VOICE_COMMANDS = {
    'stop': 'Stop',
    'give way': 'Give Way',
    'no entry': 'No Entry',
    'speed limit': 'Speed Limit 50',
    'fifty': 'Speed Limit 50',
    'pedestrian': 'Pedestrian Crossing',
    'crossing': 'Pedestrian Crossing',
    'school': 'School Ahead',
    'speed breaker': 'Speed Breaker',
    'breaker': 'Speed Breaker',
    'hairpin': 'Hairpin Bend',
    'bend': 'Hairpin Bend',
    'engage autopilot': '__ENGAGE__',
    'disengage autopilot': '__DISENGAGE__',
    'mute': '__MUTE__',
    'unmute': '__UNMUTE__',
  };

  const processVoiceCommand = (transcript) => {
    const lower = transcript.toLowerCase();
    setVoiceCmdTranscript(transcript);

    for (const [keyword, action] of Object.entries(VOICE_COMMANDS)) {
      if (lower.includes(keyword)) {
        if (action === '__ENGAGE__') {
          setAutopilotState('ENGAGED');
          speakAlert('Autopilot engaged. Level 3 autonomous mode active.');
          return;
        }
        if (action === '__DISENGAGE__') {
          setAutopilotState('STANDBY');
          speakAlert('Autopilot disengaged. Manual override active.');
          return;
        }
        if (action === '__MUTE__') {
          setVoiceEnabled(false);
          return;
        }
        if (action === '__UNMUTE__') {
          setVoiceEnabled(true);
          speakAlert('Voice alerts re-enabled.');
          return;
        }
        // Simulate a sign detection
        handleDetectedSigns(
          [{ class_name: action, confidence: 0.99, box: [180, 120, 400, 320] }],
          telemetryCondition
        );
        return;
      }
    }
    speakAlert(`Command not recognized: ${transcript}. Try saying stop, give way, or hairpin bend.`);
  };

  const startListening = () => {
    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SpeechRecognition) {
      alert('Voice commands require Chrome or Edge browser.');
      return;
    }
    const rec = new SpeechRecognition();
    rec.lang = 'en-IN';
    rec.interimResults = false;
    rec.maxAlternatives = 1;
    rec.onresult = (e) => {
      const transcript = e.results[0][0].transcript;
      processVoiceCommand(transcript);
    };
    rec.onerror = () => setIsListening(false);
    rec.onend = () => setIsListening(false);
    recognitionRef.current = rec;
    rec.start();
    setIsListening(true);
    setVoiceCmdTranscript('Listening...');
  };

  const stopListening = () => {
    recognitionRef.current?.stop();
    setIsListening(false);
  };

  // Handle system file upload for Cockpit
  const handleCockpitFileUpload = (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setUploadedFileName(file.name);
    const reader = new FileReader();
    reader.onload = (evt) => {
      const b64 = evt.target.result;
      setUploadedImageB64(b64);
      runCustomSimulation({
        lighting: 'daylight',
        weather: 'clear',
        conf_threshold: 0.25,
        image_b64: b64
      }).then((res) => {
        handleDetectedSigns(res.detections, res.condition_estimate);
        drawHUDOverlay(res.image_b64 || b64, res.detections);
      }).catch(console.error);
    };
    reader.readAsDataURL(file);
  };

  // Smooth Speedometer physics interpolation
  useEffect(() => {
    const timer = setInterval(() => {
      setCurrentSpeed((prev) => {
        if (Math.abs(prev - targetSpeed) < 1) return targetSpeed;
        return prev > targetSpeed ? prev - 2 : prev + 2;
      });
    }, 100);
    return () => clearInterval(timer);
  }, [targetSpeed]);

  // Handle Detections & Trigger AV Vehicle Responses
  const handleDetectedSigns = (detections, condition) => {
    setActiveDetections(detections || []);
    if (condition) setTelemetryCondition(condition);

    if (detections && detections.length > 0) {
      // Pick highest confidence priority sign
      const primarySign = detections[0];
      const avProfile = SIGN_VEHICLE_ACTIONS[primarySign.class_name];

      if (avProfile) {
        setTargetSpeed(avProfile.targetSpeed);
        setBrake(avProfile.brakePercent);
        setThrottle(avProfile.throttlePercent);
        setCurrentAction({
          action: avProfile.action,
          color: avProfile.color,
          icon: avProfile.icon
        });

        // Set steering for bends
        if (primarySign.class_name === 'Hairpin Bend') {
          setSteeringAngle(-35);
        } else if (primarySign.class_name === 'Give Way') {
          setSteeringAngle(12);
        } else {
          setSteeringAngle(0);
        }

        speakAlert(avProfile.voice);
      }
    } else {
      // No signs -> resume normal highway cruise
      setTargetSpeed(65);
      setBrake(0);
      setThrottle(60);
      setSteeringAngle(0);
      setCurrentAction({
        action: 'AUTONOMOUS HIGHWAY CRUISE (NO RESTRICTIONS)',
        color: '#10b981',
        icon: '🚘'
      });
    }
  };

  // Live Cam Feed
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
      runInferenceLoop();
    } catch (e) {
      alert('Camera access failed.');
    }
  };

  const stopCamera = () => {
    loopActiveRef.current = false;
    setIsCameraActive(false);
    if (webcamStreamRef.current) {
      webcamStreamRef.current.getTracks().forEach((t) => t.stop());
      webcamStreamRef.current = null;
    }
  };

  const runInferenceLoop = async () => {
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
          lighting: 'daylight',
          weather: 'clear',
          conf_threshold: 0.25,
          image_b64: b64
        });
        handleDetectedSigns(res.detections, res.condition_estimate);
        drawHUDOverlay(b64, res.detections);
      } catch (e) {
        console.error(e);
      }
    }
    if (loopActiveRef.current) {
      setTimeout(runInferenceLoop, 200);
    }
  };

  // (dataset sample effect removed — using system upload instead)

  const drawHUDOverlay = (imageB64, detections) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    const img = new Image();
    img.src = imageB64;
    img.onload = () => {
      canvas.width = img.naturalWidth || 640;
      canvas.height = img.naturalHeight || 480;
      ctx.drawImage(img, 0, 0, canvas.width, canvas.height);

      // ADAS Cockpit HUD Guidelines (Virtual Lane Corridor)
      ctx.strokeStyle = 'rgba(16, 185, 129, 0.4)';
      ctx.lineWidth = 2;
      ctx.setLineDash([8, 8]);
      ctx.beginPath();
      ctx.moveTo(canvas.width * 0.2, canvas.height);
      ctx.lineTo(canvas.width * 0.45, canvas.height * 0.55);
      ctx.moveTo(canvas.width * 0.8, canvas.height);
      ctx.lineTo(canvas.width * 0.55, canvas.height * 0.55);
      ctx.stroke();
      ctx.setLineDash([]);

      // Draw Vision Lock Boxes
      (detections || []).forEach((det) => {
        const [x1, y1, x2, y2] = det.box;
        const w = x2 - x1;
        const h = y2 - y1;

        // Target Reticle Corner Brackets
        ctx.strokeStyle = '#ef4444';
        ctx.lineWidth = 3;
        ctx.strokeRect(x1, y1, w, h);

        // Cockpit Tag Label
        ctx.fillStyle = '#ef4444';
        ctx.fillRect(x1, Math.max(0, y1 - 22), 160, 22);
        ctx.fillStyle = '#ffffff';
        ctx.font = 'bold 12px monospace';
        ctx.fillText(`TARGET: ${det.class_name}`, x1 + 6, Math.max(15, y1 - 6));
      });
    };
  };

  return (
    <div className="space-y-6">
      {/* Cockpit Top Bar */}
      <div className="bg-slate-900/90 border border-slate-800 rounded-xl p-5 shadow-2xl flex flex-col md:flex-row items-start md:items-center justify-between gap-4">
        <div>
          <div className="flex items-center gap-2.5">
            <Car className="w-6 h-6 text-emerald-400" />
            <h2 className="text-xl font-black text-white tracking-tight">
              AV Autonomous Vehicle Cockpit HUD & Voice Telemetry
            </h2>
            <span className="bg-emerald-950 text-emerald-300 text-xs px-2.5 py-0.5 rounded-full border border-emerald-800 font-mono font-bold">
              SAE LEVEL 3 AUTONOMOUS
            </span>
          </div>
          <p className="text-xs text-slate-400 mt-1">
            Real-time autonomous vehicle demonstration with ADAS speech alerts, dynamic speed cruise control, electronic brake actuation, and cockpit telemetry.
          </p>
        </div>

        {/* Audio Toggle & Pilot Mode */}
        <div className="flex items-center gap-3">
          <button
            onClick={() => setVoiceEnabled(!voiceEnabled)}
            className={`flex items-center gap-2 px-3 py-1.5 rounded-lg text-xs font-mono font-bold border transition ${
              voiceEnabled
                ? 'bg-emerald-950 text-emerald-300 border-emerald-700'
                : 'bg-slate-800 text-slate-400 border-slate-700'
            }`}
          >
            {voiceEnabled ? <Volume2 className="w-4 h-4 text-emerald-400" /> : <VolumeX className="w-4 h-4" />}
            {voiceEnabled ? 'VOICE ALERTS: ON' : 'MUTED'}
          </button>

          <button
            onClick={() => setAutopilotState(autopilotState === 'ENGAGED' ? 'STANDBY' : 'ENGAGED')}
            className={`flex items-center gap-2 px-3.5 py-1.5 rounded-lg text-xs font-mono font-black border transition ${
              autopilotState === 'ENGAGED'
                ? 'bg-blue-600 text-white border-blue-500 shadow-lg shadow-blue-900/50'
                : 'bg-amber-600 text-white border-amber-500'
            }`}
          >
            <Radio className="w-4 h-4 animate-pulse" />
            AUTOPILOT: {autopilotState}
          </button>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Main Cockpit Vision Windshield View */}
        <div className="lg:col-span-2 space-y-4">
          <div className="relative bg-slate-950 border border-slate-800 rounded-xl overflow-hidden min-h-[460px] flex items-center justify-center shadow-2xl">
            {sourceType === 'webcam' && (
              <video ref={videoRef} className="hidden" playsInline muted />
            )}

            <canvas ref={canvasRef} className="max-w-full h-auto object-contain" />

            {/* In-Windshield Live Autonomous Action Banner */}
            <div className="absolute top-4 left-4 right-4 bg-slate-950/80 backdrop-blur-md border border-slate-700/80 rounded-xl p-3 flex items-center justify-between shadow-2xl">
              <div className="flex items-center gap-3">
                <span className="text-2xl">{currentAction.icon}</span>
                <div>
                  <div className="text-[10px] uppercase font-mono tracking-wider text-slate-400">
                    Autonomous Driving Action
                  </div>
                  <div className="text-sm font-black font-mono tracking-wide" style={{ color: currentAction.color }}>
                    {currentAction.action}
                  </div>
                </div>
              </div>

              <div className="text-right">
                <div className="text-[10px] font-mono text-slate-400">TARGET SPEED</div>
                <div className="text-base font-black font-mono text-emerald-400">
                  {targetSpeed} <span className="text-xs text-slate-500">KM/H</span>
                </div>
              </div>
            </div>

            {!isCameraActive && sourceType === 'webcam' && (
              <div className="text-center p-8 space-y-3 z-10">
                <Car className="w-12 h-12 text-emerald-400 mx-auto" />
                <h4 className="text-sm font-bold text-white">Autonomous Cockpit Camera Idle</h4>
                <p className="text-xs text-slate-400 max-w-sm">
                  Turn on your camera and show traffic signs from your phone to watch the vehicle react with voice commands, braking, and speed adjustments.
                </p>
                <button
                  onClick={startCamera}
                  className="px-4 py-2 bg-emerald-600 hover:bg-emerald-500 text-white rounded-lg text-xs font-bold font-mono transition"
                >
                  Engage Live Vision
                </button>
              </div>
            )}
          </div>

          {/* Actuator Controls & Telemetry Gauge Strip */}
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 font-mono">
            {/* Speedometer */}
            <div className="bg-slate-900/90 border border-slate-800 rounded-xl p-3 text-center">
              <div className="text-[10px] text-slate-400 uppercase">Vehicle Velocity</div>
              <div className="text-2xl font-black text-white mt-1">
                {currentSpeed} <span className="text-xs text-slate-500 font-normal">km/h</span>
              </div>
              <div className="w-full bg-slate-800 h-1.5 rounded-full mt-2 overflow-hidden">
                <div 
                  className="bg-emerald-500 h-full transition-all duration-300"
                  style={{ width: `${(currentSpeed / 120) * 100}%` }}
                />
              </div>
            </div>

            {/* Brake Actuator */}
            <div className="bg-slate-900/90 border border-slate-800 rounded-xl p-3 text-center">
              <div className="text-[10px] text-slate-400 uppercase">Brake Actuation</div>
              <div className={`text-2xl font-black mt-1 ${brake > 0 ? 'text-red-400' : 'text-slate-500'}`}>
                {brake}%
              </div>
              <div className="w-full bg-slate-800 h-1.5 rounded-full mt-2 overflow-hidden">
                <div 
                  className="bg-red-500 h-full transition-all duration-300"
                  style={{ width: `${brake}%` }}
                />
              </div>
            </div>

            {/* Throttle Actuator */}
            <div className="bg-slate-900/90 border border-slate-800 rounded-xl p-3 text-center">
              <div className="text-[10px] text-slate-400 uppercase">Throttle Power</div>
              <div className="text-2xl font-black text-emerald-400 mt-1">
                {throttle}%
              </div>
              <div className="w-full bg-slate-800 h-1.5 rounded-full mt-2 overflow-hidden">
                <div 
                  className="bg-emerald-500 h-full transition-all duration-300"
                  style={{ width: `${throttle}%` }}
                />
              </div>
            </div>

            {/* Steering Vector */}
            <div className="bg-slate-900/90 border border-slate-800 rounded-xl p-3 text-center">
              <div className="text-[10px] text-slate-400 uppercase">Steering Angle</div>
              <div className="text-2xl font-black text-blue-400 mt-1">
                {steeringAngle > 0 ? `+${steeringAngle}°` : `${steeringAngle}°`}
              </div>
              <div className="text-[10px] text-slate-500 mt-2">
                {steeringAngle === 0 ? 'LANE CENTERED' : (steeringAngle < 0 ? 'VEERING LEFT' : 'VEERING RIGHT')}
              </div>
            </div>
          </div>
        </div>

        {/* Right Panel: Voice Log & Driver Controls */}
        <div className="space-y-5">
          {/* Input Vision Selector */}
          <div className="bg-slate-900/80 border border-slate-800 rounded-xl p-4 space-y-3">
            <h3 className="text-xs font-bold uppercase tracking-wider text-slate-300">
              Cockpit Vision Source
            </h3>
            <div className="grid grid-cols-2 gap-2">
              <button
                onClick={() => { setSourceType('webcam'); }}
                className={`py-2 px-3 text-xs font-bold rounded-lg border text-center transition ${
                  sourceType === 'webcam'
                    ? 'bg-emerald-600 border-emerald-500 text-white'
                    : 'bg-slate-950 border-slate-800 text-slate-400'
                }`}
              >
                Live Windshield Cam
              </button>
              <button
                onClick={() => { stopCamera(); setSourceType('upload'); }}
                className={`py-2 px-3 text-xs font-bold rounded-lg border text-center transition ${
                  sourceType === 'upload'
                    ? 'bg-blue-600 border-blue-500 text-white'
                    : 'bg-slate-950 border-slate-800 text-slate-400'
                }`}
              >
                Upload Image
              </button>
            </div>

            {/* Live Cam Controls */}
            {sourceType === 'webcam' && (
              <div className="pt-1">
                {!isCameraActive ? (
                  <button
                    onClick={startCamera}
                    className="w-full py-2 bg-emerald-600 hover:bg-emerald-500 text-white rounded-lg text-xs font-bold font-mono transition flex items-center justify-center gap-2"
                  >
                    <Play className="w-3.5 h-3.5" /> Start Cockpit Camera
                  </button>
                ) : (
                  <button
                    onClick={stopCamera}
                    className="w-full py-2 bg-red-600 hover:bg-red-500 text-white rounded-lg text-xs font-bold font-mono transition flex items-center justify-center gap-2"
                  >
                    <Square className="w-3.5 h-3.5" /> Stop Camera
                  </button>
                )}
              </div>
            )}

            {/* System File Upload */}
            {sourceType === 'upload' && (
              <div className="space-y-2 pt-1">
                {/* Hidden file input */}
                <input
                  ref={fileInputRef}
                  type="file"
                  accept="image/*"
                  className="hidden"
                  onChange={handleCockpitFileUpload}
                />

                {/* Upload drop zone */}
                <button
                  onClick={() => fileInputRef.current?.click()}
                  className="w-full py-6 border-2 border-dashed border-blue-700 hover:border-blue-500 rounded-xl text-center space-y-1 transition group bg-slate-950 hover:bg-slate-900"
                >
                  <div className="text-2xl">📁</div>
                  <div className="text-xs font-bold text-blue-400 group-hover:text-blue-300">
                    Click to browse image
                  </div>
                  <div className="text-[10px] text-slate-500">
                    JPG, PNG, WEBP — any size
                  </div>
                </button>

                {/* Show loaded file name */}
                {uploadedFileName && (
                  <div className="bg-slate-950 border border-slate-800 rounded-lg px-3 py-2 text-xs font-mono text-emerald-400 flex items-center gap-2">
                    <span className="text-emerald-500">✓</span>
                    <span className="truncate">{uploadedFileName}</span>
                  </div>
                )}

                {/* Re-run inference button (after first load) */}
                {uploadedImageB64 && (
                  <button
                    onClick={() => {
                      runCustomSimulation({
                        lighting: 'daylight', weather: 'clear',
                        conf_threshold: 0.25, image_b64: uploadedImageB64
                      }).then((res) => {
                        handleDetectedSigns(res.detections, res.condition_estimate);
                        drawHUDOverlay(res.image_b64 || uploadedImageB64, res.detections);
                      });
                    }}
                    className="w-full py-2 bg-blue-700 hover:bg-blue-600 text-white rounded-lg text-xs font-bold font-mono transition flex items-center justify-center gap-2"
                  >
                    <RefreshCw className="w-3.5 h-3.5" /> Re-run Detection
                  </button>
                )}
              </div>
            )}
          </div>

          {/* Voice Command Input */}
          <div className="bg-slate-900/80 border border-slate-800 rounded-xl p-4 space-y-3">
            <div className="flex items-center justify-between">
              <h3 className="text-xs font-bold uppercase tracking-wider text-slate-300 flex items-center gap-2">
                <Mic className="w-4 h-4 text-blue-400" />
                Voice Command Input
              </h3>
              <span className={`text-[10px] font-mono px-2 py-0.5 rounded-full border ${
                isListening
                  ? 'bg-blue-950 text-blue-300 border-blue-700 animate-pulse'
                  : 'bg-slate-950 text-slate-500 border-slate-700'
              }`}>
                {isListening ? '● LISTENING' : '○ IDLE'}
              </span>
            </div>

            <div className="bg-slate-950 border border-slate-800 rounded-lg px-3 py-2 min-h-[36px] text-xs font-mono text-slate-300">
              {voiceCmdTranscript || <span className="text-slate-600 italic">Say a command…</span>}
            </div>

            <div className="grid grid-cols-2 gap-2">
              <button
                onClick={isListening ? stopListening : startListening}
                className={`flex items-center justify-center gap-2 py-2 rounded-lg text-xs font-bold font-mono border transition ${
                  isListening
                    ? 'bg-red-600 border-red-500 text-white hover:bg-red-500'
                    : 'bg-blue-600 border-blue-500 text-white hover:bg-blue-500'
                }`}
              >
                {isListening
                  ? <><MicOff className="w-3.5 h-3.5" /> Stop</>
                  : <><Mic className="w-3.5 h-3.5" /> Speak</>
                }
              </button>
              <button
                onClick={() => setVoiceCmdTranscript('')}
                className="flex items-center justify-center gap-2 py-2 rounded-lg text-xs font-bold font-mono border bg-slate-950 border-slate-700 text-slate-400 hover:text-white transition"
              >
                <RefreshCw className="w-3.5 h-3.5" /> Clear
              </button>
            </div>

            <div className="text-[10px] text-slate-500 leading-relaxed space-y-0.5">
              <div className="font-semibold text-slate-400 mb-1">🎙 Supported Commands:</div>
              {[
                '"Stop" → Emergency brake',
                '"Give way" → Yield & decelerate',
                '"Speed limit" → Cruise 50 km/h',
                '"School" → School zone 30 km/h',
                '"Hairpin bend" → Steering adjust',
                '"Engage autopilot" / "Disengage autopilot"',
                '"Mute" / "Unmute"',
              ].map((cmd, i) => (
                <div key={i} className="text-slate-500">• {cmd}</div>
              ))}
            </div>
          </div>

          {/* Real-Time Cockpit Voice Audio Log */}
          <div className="bg-slate-900/80 border border-slate-800 rounded-xl p-4 space-y-3">
            <div className="flex items-center justify-between">
              <h3 className="text-xs font-bold uppercase tracking-wider text-slate-300 flex items-center gap-2">
                <Volume2 className="w-4 h-4 text-emerald-400" />
                ADAS Voice Telemetry Log
              </h3>
              <span className="w-2 h-2 rounded-full bg-emerald-400 animate-pulse"></span>
            </div>

            <div className="space-y-2 max-h-56 overflow-y-auto font-mono text-xs pr-1">
              {voiceLog.map((log, i) => (
                <div key={i} className="bg-slate-950/70 border border-slate-800/80 rounded-lg p-2.5 space-y-1">
                  <div className="text-[10px] text-slate-500 flex items-center justify-between">
                    <span>{log.time}</span>
                    <span className="text-emerald-400">SPEECH_OUTPUT</span>
                  </div>
                  <div className="text-slate-200 text-[11px] font-semibold leading-relaxed">
                    "{log.text}"
                  </div>
                </div>
              ))}
            </div>
          </div>

          {/* Quick Voice Simulation Buttons (Demonstration Presets) */}
          <div className="bg-slate-900/80 border border-slate-800 rounded-xl p-4 space-y-3">
            <h3 className="text-xs font-bold uppercase tracking-wider text-slate-400">
              Demo AV Sign Audio Actions
            </h3>
            <div className="grid grid-cols-2 gap-2 text-xs font-mono">
              {Object.keys(SIGN_VEHICLE_ACTIONS).map((signName) => (
                <button
                  key={signName}
                  onClick={() => handleDetectedSigns([{ class_name: signName, confidence: 0.98, box: [180, 120, 360, 300] }], telemetryCondition)}
                  className="px-2.5 py-1.5 bg-slate-950 border border-slate-800 hover:border-emerald-600 rounded text-slate-300 hover:text-white transition text-left truncate"
                >
                  {SIGN_VEHICLE_ACTIONS[signName].icon} {signName}
                </button>
              ))}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
