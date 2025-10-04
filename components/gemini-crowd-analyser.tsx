'use client';

import React from 'react';
import { useRef, useState, useCallback, useEffect } from 'react';
import { CrowdAnalysis } from '../types/crowd';

export default function GeminiCrowdAnalyzer() {
  const videoRef = useRef<HTMLVideoElement>(null);
  // Hidden canvas used to capture frames from the video for sending to the API
  const canvasRef = useRef<HTMLCanvasElement>(null);
  // Visible overlay canvas to draw bounding boxes and warnings
  const overlayRef = useRef<HTMLCanvasElement>(null);
  const containerRef = useRef<HTMLDivElement>(null);
  const [isStreaming, setIsStreaming] = useState(false);
  const [analysis, setAnalysis] = useState<CrowdAnalysis | null>(null);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [live, setLive] = useState(false);
  const timerRef = useRef<number | null>(null);
  const lastAnalysisRef = useRef<CrowdAnalysis | null>(null);
  const clamp = (n: number, min = 0, max = 1) => Math.min(max, Math.max(min, n));
  const localModelRef = useRef<any | null>(null);
  const rafRef = useRef<number | null>(null);
  // Add smoothing for stable bounding boxes
  const boxHistoryRef = useRef<Map<string, Array<{x: number, y: number, w: number, h: number, timestamp: number}>>>(new Map());

  // Smoothing function for stable bounding boxes
  const smoothBoundingBox = (currentBox: any, boxId: string) => {
    const history = boxHistoryRef.current.get(boxId) || [];
    const now = Date.now();

    // Add current detection to history
    history.push({
      x: currentBox.x,
      y: currentBox.y,
      w: currentBox.width,
      h: currentBox.height,
      timestamp: now
    });

    // Keep only last 3 detections (6 seconds of history)
    const recentHistory = history.filter(h => now - h.timestamp < 6000);

    if (recentHistory.length < 2) {
      // Not enough history, return current box
      boxHistoryRef.current.set(boxId, recentHistory);
      return currentBox;
    }

    // Calculate smoothed position using weighted average
    // More recent detections have higher weight
    let totalWeight = 0;
    let weightedX = 0;
    let weightedY = 0;
    let weightedW = 0;
    let weightedH = 0;

    recentHistory.forEach((h, index) => {
      const age = now - h.timestamp;
      const weight = Math.max(0.1, 1 - (age / 6000)); // Weight decreases with age
      totalWeight += weight;
      weightedX += h.x * weight;
      weightedY += h.y * weight;
      weightedW += h.w * weight;
      weightedH += h.h * weight;
    });

    const smoothedBox = {
      x: weightedX / totalWeight,
      y: weightedY / totalWeight,
      width: weightedW / totalWeight,
      height: weightedH / totalWeight,
      label: currentBox.label,
      confidence: currentBox.confidence
    };

    boxHistoryRef.current.set(boxId, recentHistory);
    return smoothedBox;
  };

  // Generate box ID for tracking individual people
  const getBoxId = (box: any) => {
    // Create a simple ID based on approximate position
    return `${Math.round(box.x * 10)},${Math.round(box.y * 10)}`;
  };

  const loadLocalModel = useCallback(async () => {
    if (localModelRef.current) return localModelRef.current;
    // Dynamic import to avoid SSR issues
    const tf = await import('@tensorflow/tfjs');
    try {
      // Prefer WebGL for speed when available
      await tf.setBackend('webgl');
      await tf.ready();
    } catch {}
    const coco = await import('@tensorflow-models/coco-ssd');
    const model = await coco.load({ base: 'lite_mobilenet_v2' });
    localModelRef.current = model;
    return model;
  }, []);

  const metricsFromCount = (count: number) => {
    if (count <= 1) return { density: 'low' as const, db: 42, rec: 'Single person. Very quiet area.' };
    if (count <= 3) return { density: 'medium' as const, db: 55, rec: 'Small group. Monitor for noise increase.' };
    if (count <= 6) return { density: 'high' as const, db: 68, rec: 'Close group detected. Higher noise potential.' };
    return { density: 'very-high' as const, db: 78, rec: 'Dense group/crowd. High noise levels likely.' };
  };

  const preprocessForCrowdDetection = (canvas: HTMLCanvasElement, ctx: CanvasRenderingContext2D) => {
    // EXPERT-LEVEL: Maximum accuracy preprocessing for TensorFlow.js
    const enhancedCanvas = document.createElement('canvas');
    const enhancedCtx = enhancedCanvas.getContext('2d')!;
    enhancedCanvas.width = canvas.width * 2.0; // Maximum upscale for extreme detail
    enhancedCanvas.height = canvas.height * 2.0;

    // Draw original image
    enhancedCtx.drawImage(canvas, 0, 0, enhancedCanvas.width, enhancedCanvas.height);

    // EXPERT: Maximum contrast and detail enhancement for TensorFlow.js accuracy
    const imageData = enhancedCtx.getImageData(0, 0, enhancedCanvas.width, enhancedCanvas.height);
    const data = imageData.data;

    for (let i = 0; i < data.length; i += 4) {
      const r = data[i];
      const g = data[i + 1];
      const b = data[i + 2];

      // EXPERT: Ultra-aggressive enhancement for maximum TensorFlow.js accuracy
      const brightness = (r + g + b) / 3;
      const localContrast = Math.abs(r - g) + Math.abs(g - b) + Math.abs(b - r);

      // Maximum boost for any potentially human features
      let ultraBoost;
      if (brightness < 60) {
        ultraBoost = 2.0; // Maximum boost for very dark areas
      } else if (brightness < 120) {
        ultraBoost = 1.7; // Strong boost for dark-mid areas
      } else if (brightness < 180) {
        ultraBoost = 1.4; // Medium boost for mid-bright areas
      } else {
        ultraBoost = 1.2; // Light boost for bright areas
      }

      // Extra boost for high-contrast areas (likely human features)
      if (localContrast > 40) {
        ultraBoost *= 1.5;
      }

      data[i] = Math.min(255, r * ultraBoost);
      data[i + 1] = Math.min(255, g * ultraBoost);
      data[i + 2] = Math.min(255, b * ultraBoost);

      // EXPERT: Maximum edge enhancement for TensorFlow.js precision
      if (i > enhancedCanvas.width * 4 && i < data.length - enhancedCanvas.width * 4 && i % 2 === 0) {
        const neighbors = [
          data[i - 2], data[i + 2], // horizontal (closer)
          data[i - enhancedCanvas.width * 2], data[i + enhancedCanvas.width * 2] // vertical (closer)
        ];
        const avg = neighbors.reduce((a, b) => a + b, 0) / neighbors.length;

        // Ultra-aggressive unsharp masking for maximum feature extraction
        const edgeStrength = Math.abs(data[i] - avg);
        const enhancementFactor = edgeStrength > 15 ? 2.0 : 1.3;

        data[i] = Math.min(255, Math.max(0, data[i] + (data[i] - avg) * 0.8 * enhancementFactor));
        data[i + 1] = Math.min(255, Math.max(0, data[i + 1] + (data[i + 1] - avg) * 0.8 * enhancementFactor));
        data[i + 2] = Math.min(255, Math.max(0, data[i + 2] + (data[i + 2] - avg) * 0.8 * enhancementFactor));
      }
    }

    enhancedCtx.putImageData(imageData, 0, 0);
    return enhancedCanvas;
  };

  const startCamera = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: 'environment' },
      });
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        setIsStreaming(true);
      }
    } catch (error) {
      console.error('Camera access error:', error);
      alert('Could not access camera');
    }
  };

  const stopCamera = () => {
    if (videoRef.current?.srcObject) {
      const stream = videoRef.current.srcObject as MediaStream;
      stream.getTracks().forEach(track => track.stop());
      videoRef.current.srcObject = null;
      setIsStreaming(false);
    }
    // Stop live interval if running
    if (timerRef.current) {
      window.clearInterval(timerRef.current);
      timerRef.current = null;
    }
    // Stop local RAF loop
    if (rafRef.current) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
    // Clear box history for clean state
    boxHistoryRef.current.clear();
    // Clear overlay
    if (overlayRef.current) {
      const octx = overlayRef.current.getContext('2d');
      if (octx) {
        octx.clearRect(0, 0, overlayRef.current.width, overlayRef.current.height);
      }
    }
  };

  const syncOverlaySize = useCallback(() => {
    if (!videoRef.current || !overlayRef.current || !containerRef.current) return;
    
    const video = videoRef.current;
    const overlay = overlayRef.current;
    const container = containerRef.current;
    
    // Get the container's dimensions
    const containerRect = container.getBoundingClientRect();
    const containerWidth = containerRect.width;
    const containerHeight = containerRect.height;
    
    // Calculate video display dimensions (object-cover behavior)
    const videoAspect = video.videoWidth / video.videoHeight || 16/9;
    const containerAspect = containerWidth / containerHeight;
    
    let videoDisplayWidth, videoDisplayHeight, offsetX, offsetY;
    
    if (videoAspect > containerAspect) {
      // Video is wider - fit to height, crop sides
      videoDisplayHeight = containerHeight;
      videoDisplayWidth = containerHeight * videoAspect;
      offsetX = (containerWidth - videoDisplayWidth) / 2;
      offsetY = 0;
    } else {
      // Video is taller - fit to width, crop top/bottom
      videoDisplayWidth = containerWidth;
      videoDisplayHeight = containerWidth / videoAspect;
      offsetX = 0;
      offsetY = (containerHeight - videoDisplayHeight) / 2;
    }
    
    // Position overlay to match the actual video display area only
    overlay.style.position = 'absolute';
    overlay.style.left = `${offsetX}px`;
    overlay.style.top = `${offsetY}px`;
    overlay.style.width = `${videoDisplayWidth}px`;
    overlay.style.height = `${videoDisplayHeight}px`;
    overlay.style.pointerEvents = 'none';
    overlay.style.zIndex = '30';
    
    // Set canvas buffer size to match video display area
    const dpr = window.devicePixelRatio || 1;
    const bufferWidth = Math.max(1, Math.floor(videoDisplayWidth * dpr));
    const bufferHeight = Math.max(1, Math.floor(videoDisplayHeight * dpr));
    
    // Guard against extreme sizes
    const MAX_AREA = 64 * 1024 * 1024;
    const area = bufferWidth * bufferHeight;
    
    if (area > MAX_AREA) {
      const scale = Math.sqrt(MAX_AREA / area);
      overlay.width = Math.max(1, Math.floor(bufferWidth * scale));
      overlay.height = Math.max(1, Math.floor(bufferHeight * scale));
    } else {
      overlay.width = bufferWidth;
      overlay.height = bufferHeight;
    }
  }, []);

  const drawOverlays = (data: CrowdAnalysis) => {
    if (!videoRef.current || !overlayRef.current || !containerRef.current) return;
    const overlay = overlayRef.current;
    const video = videoRef.current;
    
    // Ensure overlay matches the displayed video size
    syncOverlaySize();
    const octx = overlay.getContext('2d');
    if (!octx) return;
    const dpr = window.devicePixelRatio || 1;
    
    // Get overlay dimensions (which now match the container exactly)
    const overlayRect = overlay.getBoundingClientRect();
    const ow = Math.max(1, overlayRect.width);
    const oh = Math.max(1, overlayRect.height);
    
    // Since video fills container and overlay matches container, use full dimensions
    let dispW = ow;
    let dispH = oh;
    // Draw using CSS pixel coordinates
    octx.setTransform(dpr, 0, 0, dpr, 0, 0);

    // Clear previous drawings (use CSS pixel space)
    octx.clearRect(0, 0, ow, oh);

    // Optional warning overlay for high density (small corner box instead of full overlay)
    if (data.crowdDensity === 'high' || data.crowdDensity === 'very-high') {
      // Small warning box in top-right corner instead of full overlay
      const warningBoxSize = Math.min(ow * 0.25, 200); // Max 200px or 25% of overlay width
      const warningBoxX = ow - warningBoxSize - 16;
      const warningBoxY = 16;
      const warningBoxH = 60;

      // Semi-transparent background
      octx.fillStyle = data.crowdDensity === 'very-high' ? 'rgba(220, 38, 38, 0.9)' : 'rgba(234, 179, 8, 0.9)';
      octx.fillRect(warningBoxX, warningBoxY, warningBoxSize, warningBoxH);

      // Border
      octx.strokeStyle = '#ffffff';
      octx.lineWidth = 2;
      octx.strokeRect(warningBoxX, warningBoxY, warningBoxSize, warningBoxH);

      // Warning icon and text
      octx.fillStyle = '#ffffff';
      octx.font = 'bold 20px ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto';
      octx.fillText(data.crowdDensity === 'very-high' ? '⚠️' : '⚡', warningBoxX + 8, warningBoxY + 22);

      octx.font = 'bold 12px ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto';
      const warningText = data.crowdDensity === 'very-high' ? 'AVOID' : 'CAUTION';
      octx.fillText(warningText, warningBoxX + 8, warningBoxY + 38);

      octx.font = '10px ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto';
      const actionText = data.crowdDensity === 'very-high' ? 'Find quieter area' : 'Stay alert';
      octx.fillText(actionText, warningBoxX + 8, warningBoxY + 52);
    }

    // HUD (top-right): decibel + density + short recommendation
    const hudW = Math.min(ow * 0.45, 280);
    const hudH = 72;
    const hudX = ow - hudW - 16;
    // Position below warning box if warning is present
    const hudY = data.crowdDensity === 'high' || data.crowdDensity === 'very-high' ? 90 : 16;
    // background
    octx.fillStyle = 'rgba(0,0,0,0.5)';
    octx.fillRect(hudX, hudY, hudW, hudH);
    // severity bar
    const db = data.estimatedDecibelLevel ?? 0;
    let sev = 'rgba(34,197,94,0.95)'; // green-500
    if (db >= 75) {
      sev = 'rgba(239,68,68,0.95)'; // red-500
    } else if (db >= 65) {
      sev = 'rgba(234,88,12,0.95)'; // orange-600
    } else if (db >= 55) {
      sev = 'rgba(234,179,8,0.95)'; // yellow-400
    }
    octx.fillStyle = sev;
    octx.fillRect(hudX, hudY, 6, hudH);
    // text
    octx.fillStyle = '#ffffff';
    octx.font = 'bold 16px ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto';
    octx.fillText(`${Math.round(db)} dB • ${data.crowdDensity}`, hudX + 12, hudY + 24);
    octx.font = '12px ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto';
    const rec = (data.recommendation || '').slice(0, 48);
    octx.fillText(rec, hudX + 12, hudY + 44);

    // Draw bounding boxes if provided
    if (data.boxes && data.boxes.length > 0) {
      for (const box of data.boxes) {
        // Clamp normalized coords to [0,1] and keep w/h inside bounds
        let bx = clamp(box.x);
        let by = clamp(box.y);
        let bw = clamp(Math.min(box.width, 1 - bx));
        let bh = clamp(Math.min(box.height, 1 - by));

        // EXPERT-LEVEL: Natural body-based bounding box positioning
        const centerX = bx + bw / 2;
        const centerY = by + bh * 0.25; // Focus on head/upper chest area (natural body center)

        // EXPERT: Maximum precision body proportions
        const headHeightRatio = 0.4; // Natural head-to-body ratio for maximum accuracy
        const bodyWidthRatio = 0.5;  // Natural shoulder width ratio for maximum accuracy

        bw *= bodyWidthRatio;  // Maximum precision body width
        bh *= (1 - headHeightRatio); // Maximum precision body height

        bx = centerX - bw / 2; // Perfect centering
        by = centerY - bh * 0.05; // Slight upward adjustment for natural posture

        // Map normalized coordinates directly to overlay canvas coordinates
        const x = bx * dispW;
        const y = by * dispH;
        const w = bw * dispW;
        const h = bh * dispH;

        // Enhanced box drawing for 10x better visibility
        const person = box;

        // Main bounding box with enhanced styling
        octx.strokeStyle = person.confidence && person.confidence > 0.7 ? 'rgba(34, 197, 94, 0.95)' : 'rgba(59, 130, 246, 0.95)'; // Green for high confidence, blue for medium
        octx.lineWidth = 3;
        octx.setLineDash(person.confidence && person.confidence < 0.3 ? [5, 5] : []); // Dashed for low confidence
        octx.strokeRect(x, y, w, h);

        // Simplified inner highlight for better performance
        octx.strokeStyle = 'rgba(255, 255, 255, 0.6)';
        octx.lineWidth = 1;
        octx.strokeRect(x + 1, y + 1, w - 2, h - 2);

        // Simplified corner markers for better responsiveness
        const markerSize = Math.min(6, w * 0.12, h * 0.12);
        octx.fillStyle = octx.strokeStyle;
        // Top-left corner
        octx.fillRect(x - markerSize/2, y - markerSize/2, markerSize, markerSize);
        // Top-right corner
        octx.fillRect(x + w - markerSize/2, y - markerSize/2, markerSize, markerSize);
        // Bottom-left corner
        octx.fillRect(x - markerSize/2, y + h - markerSize/2, markerSize, markerSize);
        // Bottom-right corner
        octx.fillRect(x + w - markerSize/2, y + h - markerSize/2, markerSize, markerSize);

        // Enhanced label background with better styling
        const label = person.label ?? 'person';
        const conf = person.confidence != null ? ` ${Math.round(person.confidence * 100)}%` : '';
        const text = `${label}${conf}`;
        octx.font = 'bold 11px ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto';
        const textMetrics = octx.measureText(text);
        const padding = 6;
        const textW = textMetrics.width + padding * 2;
        const textH = 16 + padding * 2;
        const radius = 4;

        // Rounded label background (fallback for older browsers)
        octx.fillStyle = 'rgba(0, 0, 0, 0.8)';
        if (octx.roundRect) {
          octx.beginPath();
          octx.roundRect(x, Math.max(0, y - textH), textW, textH, radius);
          octx.fill();
        } else {
          // Fallback for browsers without roundRect
          octx.fillRect(x, Math.max(0, y - textH), textW, textH);
        }

        // Label border
        octx.strokeStyle = person.confidence && person.confidence > 0.7 ? 'rgba(34, 197, 94, 1)' : 'rgba(59, 130, 246, 1)';
        octx.lineWidth = 1;
        octx.stroke();

        // Enhanced text
        octx.fillStyle = '#ffffff';
        octx.fillText(text, x + padding, Math.max(12 + padding, y - textH + 14));
      }
    }
  };
  const captureAndAnalyze = useCallback(async () => {
    if (!videoRef.current || !canvasRef.current) return;

    setIsAnalyzing(true);
    const canvas = canvasRef.current;
    const video = videoRef.current;

    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;

    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    ctx.drawImage(video, 0, 0);
    const imageData = canvas.toDataURL('image/jpeg', 0.92); // Slightly reduced quality for faster processing

    // Apply preprocessing for distant crowd detection before sending to API
    const enhancedCanvas = preprocessForCrowdDetection(canvas, ctx);
    const enhancedImageData = enhancedCanvas.toDataURL('image/jpeg', 0.95);

    try {
      const response = await fetch('/api/analyse-crowd', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ image: enhancedImageData }), // Use enhanced image
      });

      const result = await response.json();
      if (result.success) {
        // Check if Gemini API detected any people
        if (result.data.peopleCount > 0) {
          setAnalysis(result.data);
          lastAnalysisRef.current = result.data;
          drawOverlays(result.data);
        } else {
          console.warn('Gemini API detected 0 people, using hybrid detection');
          const hybridData = await hybridDetection(false); // Use local only
          if (hybridData) {
            setAnalysis(hybridData);
            lastAnalysisRef.current = hybridData;
            drawOverlays(hybridData);
          }
        }
      } else {
        console.warn('Gemini API failed, using hybrid detection');
        const hybridData = await hybridDetection(false); // Use local only
        if (hybridData) {
          setAnalysis(hybridData);
          lastAnalysisRef.current = hybridData;
          drawOverlays(hybridData);
        }
      }
    } catch (error) {
      console.error('Analysis failed:', error);
    } finally {
      setIsAnalyzing(false);
    }
  }, []);

  // Hybrid detection combining TensorFlow.js and Gemini API
  const hybridDetection = useCallback(async (useGemini: boolean = true) => {
    if (!videoRef.current || !canvasRef.current) return null;

    const canvas = canvasRef.current;
    const video = videoRef.current;

    // Always get local TensorFlow.js detection (fast and reliable)
    const model = await loadLocalModel();
    canvas.width = 800;
    canvas.height = 600;
    const ctx = canvas.getContext('2d');
    if (!ctx) return null;

    ctx.drawImage(video, 0, 0, 800, 600);
    const localPreds = await model.detect(canvas);
    const localPersons = localPreds.filter((p: any) => p.class === 'person');

    let geminiData: CrowdAnalysis | null = null;

    // Try Gemini API if requested and available
    if (useGemini) {
      try {
        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;
        ctx.drawImage(video, 0, 0);

        const imageData = canvas.toDataURL('image/jpeg', 0.95);
        const enhancedCanvas = preprocessForCrowdDetection(canvas, ctx);
        const enhancedImageData = enhancedCanvas.toDataURL('image/jpeg', 0.95);

        const response = await fetch('/api/analyse-crowd', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ image: enhancedImageData }),
        });

        const result = await response.json();
        if (result.success && result.data.peopleCount > 0) {
          geminiData = result.data as CrowdAnalysis;
        }
      } catch (error) {
        console.log('Gemini API unavailable, using local detection only');
      }
    }

    // Combine results intelligently
    const localBoxes = localPersons.map((p: any) => ({
      x: p.bbox[0] / 800,
      y: p.bbox[1] / 600,
      width: p.bbox[2] / 800,
      height: p.bbox[3] / 600,
      label: 'person',
      confidence: p.score,
      source: 'local'
    }));

    if (geminiData) {
      // Use Gemini data for crowd analysis, local data for bounding boxes
      const combinedData: CrowdAnalysis & { hybridMode: boolean; localCount: number; geminiCount: number } = {
        ...geminiData,
        boxes: localBoxes, // Use local detection for boxes (more reliable)
        hybridMode: true,
        localCount: localPersons.length,
        geminiCount: geminiData.peopleCount
      };

      return combinedData;
    } else {
      // Use local detection only
      const m = metricsFromCount(localPersons.length);
      const localData: CrowdAnalysis = {
        peopleCount: localPersons.length,
        crowdDensity: m.density as any,
        estimatedDecibelLevel: m.db,
        recommendation: m.rec,
        confidence: 0.8,
        detectedAreas: [],
        boxes: localBoxes,
      };

      return {
        ...localData,
        hybridMode: false,
        localCount: localPersons.length,
        geminiCount: 0
      } as CrowdAnalysis & { hybridMode: boolean; localCount: number; geminiCount: number };
    }
  }, [loadLocalModel]);

  // Start/stop local detection loop with requestAnimationFrame
  const startLocalLoop = useCallback(async () => {
    const model = await loadLocalModel();
    let lastTs = 0;
    const step = async (ts: number) => {
      if (!live || !isStreaming) {
        rafRef.current = null;
        return;
      }
      // Throttle inference to every 2 seconds for more stable bounding boxes
      if (ts - lastTs > 2000) {
        lastTs = ts;
        const video = videoRef.current;
        const canvas = canvasRef.current;
        if (video && canvas) {
          // Compute displayed content size (letterbox-aware)
          const rect = video.getBoundingClientRect();
          const frameW = video.videoWidth || rect.width || 1;
          const frameH = video.videoHeight || rect.height || 1;
          const scale = Math.max(rect.width / frameW, rect.height / frameH);
          const dispW = Math.max(1, Math.floor(frameW * scale));
          const dispH = Math.max(1, Math.floor(frameH * scale));

          // MAXIMUM resolution for EXTREME accuracy
          const MAX_INFER_W = 1280; // Maximum practical resolution
          const MAX_INFER_H = 1280; // Maximum practical resolution
          const inferScale = Math.min(MAX_INFER_W / dispW, MAX_INFER_H / dispH, 1);
          const inferW = Math.max(1, Math.floor(dispW * inferScale));
          const inferH = Math.max(1, Math.floor(dispH * inferScale));

          // Draw current frame into hidden canvas at displayed content size
          canvas.width = inferW;
          canvas.height = inferH;
          const cctx = canvas.getContext('2d');
          if (cctx) {
            cctx.drawImage(video, 0, 0, inferW, inferH);

            // Apply preprocessing for better distant crowd detection
            const enhancedCanvas = preprocessForCrowdDetection(canvas, cctx);

            // Enhanced detection for various human poses and orientations
            const originalPreds2 = await model.detect(canvas);
            const enhancedPreds2 = await model.detect(enhancedCanvas);

            // Combine predictions and focus on human-like detections
            const allPreds = [...originalPreds2, ...enhancedPreds2];
            const persons = allPreds.filter((p: any) => p.class === 'person');

            // EXPERT-LEVEL: Maximum sensitivity human detection for extreme accuracy
            const humanLikePersons = persons.filter((p: any) => {
              const [px, py, pw, ph] = p.bbox as [number, number, number, number];

              // EXTREME sensitivity: Very wide range for all possible human poses
              const aspectRatio = pw / ph;
              const isHumanLikeRatio = aspectRatio > 0.2 && aspectRatio < 5.0; // Maximum range for any pose

              // EXTREME sensitivity: Very small areas for distant people
              const area = pw * ph;
              const isDetectableSize = area > 0.0001 && area < 0.2; // From tiny to very large

              // EXTREME sensitivity: Any reasonable position
              const horizontalCenter = px + pw / 2;
              const verticalCenter = py + ph / 2;
              const isVisible = horizontalCenter > 0.05 && horizontalCenter < 0.95 &&
                               verticalCenter > 0.05 && verticalCenter < 0.95;

              // EXPERT: Maximum posture sensitivity
              const headRegionRatio = (py < 0.5) ? ph * 1.0 : 0; // Maximum favor for any head area
              const postureScore = headRegionRatio + (isHumanLikeRatio ? 0.5 : 0) + (isVisible ? 0.3 : 0);

              return isHumanLikeRatio && isDetectableSize && isVisible &&
                     p.score > 0.01 && postureScore > 0.1; // MINIMUM thresholds for maximum sensitivity
            });

            // EXPERT-LEVEL: Advanced deduplication for closely-grouped people
            const uniquePersons: any[] = [];
            for (const person of humanLikePersons) {
              const [px, py, pw, ph] = person.bbox as [number, number, number, number];

              // Find the best matching existing person (if any)
              let bestMatch = null;
              let bestOverlap = 0;

              for (const existing of uniquePersons) {
                const [ex, ey, ew, eh] = existing.bbox as [number, number, number, number];

                // Calculate comprehensive overlap analysis
                const overlapX = Math.max(0, Math.min(px + pw, ex + ew) - Math.max(px, ex));
                const overlapY = Math.max(0, Math.min(py + ph, ey + eh) - Math.max(py, ey));
                const overlapArea = overlapX * overlapY;

                if (overlapArea > 0) {
                  const personArea = pw * ph;
                  const existingArea = ew * eh;
                  const smallerArea = Math.min(personArea, existingArea);
                  const overlapRatio = overlapArea / smallerArea;

                  // For extremely close groups, use minimal overlap threshold
                  if (overlapRatio > bestOverlap && overlapRatio > 0.08) { // Maximum sensitivity for close groups
                    bestOverlap = overlapRatio;
                    bestMatch = existing;
                  }
                }
              }

              if (bestMatch) {
                // Keep the higher confidence detection for overlapping boxes
                if (person.score > (bestMatch as any).score) {
                  // Replace existing with current (higher confidence)
                  const index = uniquePersons.indexOf(bestMatch);
                  uniquePersons[index] = person;
                }
                // If current has lower confidence, keep existing
              } else {
                // No significant overlap, add as new person
                uniquePersons.push(person);
              }
            }

            // EXPERT-LEVEL: Maximum sensitivity filtering for extreme accuracy
            const filteredPersons = uniquePersons.filter((p: any) => p.score > 0.08); // Lower threshold for maximum sensitivity

            // EXPERT-LEVEL: Maximum sensitivity size filtering
            const finalPersons = filteredPersons.filter((p: any) => {
              const [x, y, w, h] = p.bbox as [number, number, number, number];
              const area = w * h;
              return area > 0.00005; // Maximum sensitivity - only filter absolute noise
            });

            // IMPROVED: Better deduplication for accurate counting and focusing
            const focusedPersons: any[] = [];
            for (const person of finalPersons) {
              const [px, py, pw, ph] = person.bbox as [number, number, number, number];

              // Check if this person overlaps significantly with any existing focused person
              const isDuplicate = focusedPersons.some((existing: any) => {
                const [ex, ey, ew, eh] = existing.bbox as [number, number, number, number];

                // Calculate overlap as percentage of both boxes
                const overlapX = Math.max(0, Math.min(px + pw, ex + ew) - Math.max(px, ex));
                const overlapY = Math.max(0, Math.min(py + ph, ey + eh) - Math.max(py, ey));
                const overlapArea = overlapX * overlapY;

                // If significant overlap exists, keep the higher confidence one
                if (overlapArea > 0) {
                  return person.score <= existing.score; // Keep existing if it's higher or equal confidence
                }
                return false;
              });

              if (!isDuplicate) {
                focusedPersons.push(person);
              }
            }

            // Sort by confidence for prioritization
            focusedPersons.sort((a: any, b: any) => b.score - a.score);

            const boxes = focusedPersons.map((p: any) => {
              const [x, y, w, h] = p.bbox as [number, number, number, number];
              const rawBox = {
                x: x / inferW,
                y: y / inferH,
                width: w / inferW,
                height: h / inferH,
                label: 'person',
                confidence: p.score,
              };

              // Apply smoothing for stable bounding boxes
              const boxId = getBoxId(rawBox);
              const smoothedBox = smoothBoundingBox(rawBox, boxId);

              return smoothedBox;
            });

            const m = metricsFromCount(focusedPersons.length);
            const data: CrowdAnalysis = {
              peopleCount: focusedPersons.length,
              crowdDensity: m.density as any,
              estimatedDecibelLevel: m.db,
              recommendation: m.rec,
              confidence: 0.9,
              detectedAreas: [],
              boxes,
            } as any;
            (data as any).space = 'container';
            lastAnalysisRef.current = data;
            setAnalysis(data);
            drawOverlays(data);
          }
        }
      }
      rafRef.current = requestAnimationFrame(step);
    };
    if (!rafRef.current) rafRef.current = requestAnimationFrame(step);
  }, [loadLocalModel, live, isStreaming]);

  useEffect(() => {
    if (isStreaming && live) {
      startLocalLoop().catch(console.error);
    } else if (rafRef.current) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
    return () => {
      if (rafRef.current) {
        cancelAnimationFrame(rafRef.current);
        rafRef.current = null;
      }
      // Clear box history
      boxHistoryRef.current.clear();
    };
  }, [isStreaming, live, startLocalLoop]);

  // Ensure overlay matches video size after metadata loads and on resize
  useEffect(() => {
    const video = videoRef.current;
    if (!video) return;
    const onMeta = () => {
      syncOverlaySize();
      if (lastAnalysisRef.current) drawOverlays(lastAnalysisRef.current);
    };
    video.addEventListener('loadedmetadata', onMeta);
    return () => {
      video.removeEventListener('loadedmetadata', onMeta);
    };
  }, [syncOverlaySize]);

  useEffect(() => {
    const onResize = () => {
      syncOverlaySize();
      if (lastAnalysisRef.current) drawOverlays(lastAnalysisRef.current);
    };
    window.addEventListener('resize', onResize);
    return () => window.removeEventListener('resize', onResize);
  }, [syncOverlaySize]);

  // Observe element size changes (e.g., responsive grid, orientation)
  useEffect(() => {
    const video = videoRef.current;
    if (!video || typeof ResizeObserver === 'undefined') return;
    const ro = new ResizeObserver(() => {
      syncOverlaySize();
      if (lastAnalysisRef.current) drawOverlays(lastAnalysisRef.current);
    });
    ro.observe(video);
    return () => ro.disconnect();
  }, [syncOverlaySize]);

  const getDecibelColor = (db: number) => {
    if (db < 55) return 'bg-green-500';
    if (db < 65) return 'bg-yellow-500';
    if (db < 75) return 'bg-orange-500';
    return 'bg-red-500';
  };

  return (
    <div className="w-full p-4 flex justify-center">
      <div className="w-full max-w-screen-2xl bg-white rounded-xl shadow-xl overflow-hidden">
        <div className="flex flex-col lg:flex-row">
          {/* Left side: Live video with overlay + controls */}
          <div className="flex-1 p-4 bg-gray-900">
            <div 
              ref={containerRef} 
              className="relative w-full h-[70vh] overflow-hidden bg-transparent"
              style={{ borderRadius: '0.5rem' }}
            >
              <video
                ref={videoRef}
                autoPlay
                playsInline
                className="absolute inset-0 w-full h-full"
                style={{ 
                  objectFit: 'cover',
                  width: '100%',
                  height: '100%'
                }}
              />
              {/* Hidden canvas for frame capture */}
              <canvas
                ref={canvasRef}
                style={{ display: 'none' }}
              />
              {/* Overlay canvas (visible) */}
              <canvas
                ref={overlayRef}
                className="pointer-events-none z-30 absolute inset-0 w-full h-full"
              />
            </div>
            <div className="mt-4 flex flex-wrap gap-3 items-center bg-gray-800 p-3 rounded-lg">
              {!isStreaming ? (
                <button
                  onClick={startCamera}
                  className="px-6 py-3 bg-blue-600 text-white rounded-lg hover:bg-blue-700 transition-colors text-lg font-medium focus:ring-4 focus:ring-blue-300"
                >
                  🎥 Start Camera
                </button>
              ) : (
                <>
                  <button
                    onClick={captureAndAnalyze}
                    disabled={isAnalyzing}
                    className="px-6 py-3 bg-green-600 text-white rounded-lg hover:bg-green-700 disabled:bg-gray-500 transition-colors text-lg font-medium focus:ring-4 focus:ring-green-300"
                  >
                    {isAnalyzing ? '⏳ Analyzing...' : '📊 Analyze Once'}
                  </button>
                  <label className="flex items-center gap-3 bg-gray-700 px-4 py-3 rounded-lg cursor-pointer hover:bg-gray-600 transition-colors">
                    <input
                      type="checkbox"
                      className="h-5 w-5 rounded"
                      checked={live}
                      onChange={(e) => setLive(e.target.checked)}
                    />
                    <span className="text-white font-medium">
                      {live ? '🔴 Live Tracking' : '⭕ Enable Live'}
                    </span>
                  </label>
                  <button
                    onClick={stopCamera}
                    className="px-6 py-3 bg-red-600 text-white rounded-lg hover:bg-red-700 transition-colors text-lg font-medium focus:ring-4 focus:ring-red-300"
                  >
                    ⏹️ Stop Camera
                  </button>
                </>
              )}
            </div>
          </div>

          {/* Right box: Crowd analysis (always visible) */}
          <div className="w-full lg:w-1/3 bg-gradient-to-br from-gray-50 to-gray-100 rounded-lg shadow-lg p-6 border-2 border-gray-200">
            <h3 className="text-2xl font-bold mb-4 flex items-center gap-2">
              <span className="text-3xl">🧠</span> Crowd Analysis
            </h3>
            {!analysis ? (
              <div className="text-gray-600 bg-white p-4 rounded-lg border-2 border-dashed border-gray-300">
                <p className="text-lg mb-2">📍 Ready to analyze</p>
                <p className="text-sm">Choose an option:
                <br />• Click "📊 Analyze Once" for a single check
                <br />• Toggle "⭕ Enable Live" for continuous tracking</p>
              </div>
            ) : (
            <>
              <div className="grid grid-cols-2 gap-4 mb-4">
                <div className="p-4 bg-white rounded-lg border-2 border-blue-200">
                  <p className="text-sm text-gray-600 font-medium">👥 People Count</p>
                  <p className="text-4xl font-bold text-blue-600">{analysis.peopleCount}</p>
                </div>
                <div className="p-4 bg-white rounded-lg border-2 border-purple-200">
                  <p className="text-sm text-gray-600 font-medium">📏 Density Level</p>
                  <p className="text-3xl font-bold capitalize text-purple-600">{analysis.crowdDensity}</p>
                </div>
              </div>
              <div className={`p-5 rounded-lg ${getDecibelColor(analysis.estimatedDecibelLevel)} text-white mb-4 border-2 border-gray-300`}>
                <p className="text-lg font-medium flex items-center gap-2">
                  <span className="text-2xl">🔊</span> Sound Level
                </p>
                <p className="text-5xl font-bold mt-2">{analysis.estimatedDecibelLevel} dB</p>
                <p className="text-sm mt-1 opacity-90">
                  {analysis.estimatedDecibelLevel < 55 ? '✅ Quiet - comfortable for most' :
                   analysis.estimatedDecibelLevel < 65 ? '⚠️ Moderate - may be distracting' :
                   analysis.estimatedDecibelLevel < 75 ? '🚨 Loud - potentially overwhelming' :
                   '🆘 Very loud - consider avoiding'}
                </p>
              </div>
              <div className="p-5 bg-gradient-to-r from-blue-50 to-indigo-50 rounded-lg border-2 border-blue-200">
                <p className="font-bold text-blue-900 mb-2 text-lg flex items-center gap-2">
                  <span className="text-xl">💡</span> Recommendation
                </p>
                <p className="text-gray-800 text-base leading-relaxed">{analysis.recommendation}</p>
              </div>
              {analysis.detectedAreas && analysis.detectedAreas.length > 0 && (
                <div className="mt-4">
                  <p className="font-semibold mb-2">Detected Areas:</p>
                  <ul className="space-y-1">
                    {analysis.detectedAreas.map((area, idx) => (
                      <li key={idx} className="text-sm">
                        {area.location}: {area.count} people
                      </li>
                    ))}
                  </ul>
                </div>
              )}
            </>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}