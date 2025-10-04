export interface BoundingBox {
  // Normalized coordinates relative to the image/frame (0-1 range)
  x: number;
  y: number;
  width: number;
  height: number;
  label?: string;
  confidence?: number; // 0-1
}

export interface CrowdAnalysis {
  peopleCount: number;
  crowdDensity: 'low' | 'medium' | 'high' | 'very-high';
  estimatedDecibelLevel: number;
  recommendation: string;
  confidence: number;
  detectedAreas: Array<{
    location: string;
    count: number;
  }>;
  // Optional bounding boxes to draw overlays on the live feed
  boxes?: BoundingBox[];
}

export interface AnalysisResponse {
  success: boolean;
  data?: CrowdAnalysis;
  error?: string;
}