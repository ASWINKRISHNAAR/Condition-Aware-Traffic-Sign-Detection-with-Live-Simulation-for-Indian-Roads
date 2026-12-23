import React, { useState, useEffect } from 'react';
import { Camera, Film, Sparkles, BarChart2, Shield, Cpu, Activity, AlertCircle } from 'lucide-react';
import ImageTab from './components/ImageTab';
import VideoTab from './components/VideoTab';
import SimulationTab from './components/SimulationTab';
import CustomSimulationTab from './components/CustomSimulationTab';
import BenchmarkTab from './components/BenchmarkTab';
import AutonomousCockpitTab from './components/AutonomousCockpitTab';
import { fetchHealth, fetchVariants } from './api';

export default function App() {
  const [activeTab, setActiveTab] = useState('image'); // 'image', 'video', 'simulation', 'benchmark'
  const [health, setHealth] = useState(null);
  const [variants, setVariants] = useState([]);
  const [activeVariant, setActiveVariant] = useState('v7_video_voting');

  useEffect(() => {
    fetchHealth()
      .then((data) => {
        setHealth(data);
        if (data.active_variant) setActiveVariant(data.active_variant);
      })
      .catch((err) => console.error('Backend connection error:', err));

    fetchVariants()
      .then((data) => setVariants(data))
      .catch((err) => console.error('Failed to load variants:', err));
  }, []);

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 flex flex-col font-sans">
      {/* Top Header */}
      <header className="border-b border-slate-800 bg-slate-900/80 backdrop-blur sticky top-0 z-50">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 h-16 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="w-10 h-10 rounded-xl bg-gradient-to-tr from-emerald-600 to-teal-500 flex items-center justify-center shadow-lg shadow-emerald-950/50">
              <Shield className="w-5 h-5 text-white" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h1 className="font-extrabold text-white text-base tracking-tight">
                  Condition-Aware Traffic Sign Detector
                </h1>
                <span className="bg-emerald-950 text-emerald-400 text-[10px] font-bold px-2 py-0.5 rounded-full border border-emerald-800">
                  Indian Roads Edition
                </span>
              </div>
              <p className="text-[11px] text-slate-400">
                Lightweight YOLOv8n + P2 Head + CBAM + FiLM Condition Modulation + Video Voting
              </p>
            </div>
          </div>

          {/* Telemetry / Device HUD */}
          <div className="flex items-center gap-3">
            <div className="hidden sm:flex items-center gap-2 bg-slate-950/80 border border-slate-800 px-3 py-1.5 rounded-lg text-xs font-mono">
              <span className="w-2 h-2 rounded-full bg-emerald-400 animate-pulse"></span>
              <span className="text-slate-400">Mode:</span>
              <span className="text-emerald-400 font-semibold">{health?.mode || 'Mock Detector (Physics Simulator)'}</span>
            </div>

            <div className="flex items-center gap-1.5 bg-slate-950/80 border border-slate-800 px-3 py-1.5 rounded-lg text-xs font-mono text-slate-300">
              <Cpu className="w-3.5 h-3.5 text-emerald-400" />
              <span>{health?.device?.toUpperCase() || 'CPU'}</span>
            </div>
          </div>
        </div>

        {/* Tab Navigation */}
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 flex items-center gap-2 overflow-x-auto border-t border-slate-800/60 pt-1 pb-1">
          <button
            onClick={() => setActiveTab('image')}
            className={`flex items-center gap-2 px-4 py-2 rounded-lg text-xs font-bold transition whitespace-nowrap ${
              activeTab === 'image'
                ? 'bg-emerald-600 text-white shadow-md shadow-emerald-950/50'
                : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800/40'
            }`}
          >
            <Camera className="w-4 h-4" />
            Image Inference
          </button>

          <button
            onClick={() => setActiveTab('video')}
            className={`flex items-center gap-2 px-4 py-2 rounded-lg text-xs font-bold transition whitespace-nowrap ${
              activeTab === 'video'
                ? 'bg-emerald-600 text-white shadow-md shadow-emerald-950/50'
                : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800/40'
            }`}
          >
            <Film className="w-4 h-4" />
            Video Voting Review
          </button>

          <button
            onClick={() => setActiveTab('simulation')}
            className={`flex items-center gap-2 px-4 py-2 rounded-lg text-xs font-bold transition whitespace-nowrap ${
              activeTab === 'simulation'
                ? 'bg-emerald-600 text-white shadow-md shadow-emerald-950/50'
                : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800/40'
            }`}
          >
            <Sparkles className="w-4 h-4" />
            Live Scene Simulator & Stress Sweep
          </button>

          <button
            onClick={() => setActiveTab('custom_sim')}
            className={`flex items-center gap-2 px-4 py-2 rounded-lg text-xs font-bold transition whitespace-nowrap ${
              activeTab === 'custom_sim'
                ? 'bg-emerald-600 text-white shadow-md shadow-emerald-950/50'
                : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800/40'
            }`}
          >
            <Activity className="w-4 h-4" />
            Custom Real Dataset & Condition Simulation
          </button>

          <button
            onClick={() => setActiveTab('benchmark')}
            className={`flex items-center gap-2 px-4 py-2 rounded-lg text-xs font-bold transition whitespace-nowrap ${
              activeTab === 'benchmark'
                ? 'bg-emerald-600 text-white shadow-md shadow-emerald-950/50'
                : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800/40'
            }`}
          >
            <BarChart2 className="w-4 h-4" />
            Ablation Benchmark (8 Priority Signs)
          </button>

          <button
            onClick={() => setActiveTab('cockpit')}
            className={`flex items-center gap-2 px-4 py-2 rounded-lg text-xs font-bold transition whitespace-nowrap ${
              activeTab === 'cockpit'
                ? 'bg-blue-600 text-white shadow-md shadow-blue-950/50'
                : 'text-blue-400 hover:text-blue-200 hover:bg-slate-800/40'
            }`}
          >
            <Shield className="w-4 h-4" />
            AV Cockpit HUD & Voice Telemetry
          </button>
        </div>
      </header>

      {/* Main Content Viewport */}
      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 lg:px-8 py-6">
        {activeTab === 'image' && (
          <ImageTab activeVariant={activeVariant} variants={variants} />
        )}
        {activeTab === 'video' && (
          <VideoTab />
        )}
        {activeTab === 'simulation' && (
          <SimulationTab activeVariant={activeVariant} variants={variants} />
        )}
        {activeTab === 'custom_sim' && (
          <CustomSimulationTab activeVariant={activeVariant} />
        )}
        {activeTab === 'benchmark' && (
          <BenchmarkTab onSelectVariant={(id) => setActiveVariant(id)} />
        )}
        {activeTab === 'cockpit' && (
          <AutonomousCockpitTab />
        )}
      </main>

      {/* Footer */}
      <footer className="border-t border-slate-800/80 bg-slate-900/60 py-4 text-center text-xs text-slate-500 font-mono">
        Condition-Aware Indian Traffic Sign Detection System • IRC-67 Standard • Real-Time Edge Hardware Optimized
      </footer>
    </div>
  );
}
