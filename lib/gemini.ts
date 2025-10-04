import { GoogleGenerativeAI } from '@google/generative-ai';

const genAI = new GoogleGenerativeAI(process.env.GEMINI_API_KEY || '');

export async function analyzeCrowdImage(imageData: string): Promise<any> {
  const model = genAI.getGenerativeModel({ model: 'gemini-2.5-flash' });
  const prompt = `You are an EXPERT-LEVEL human detection system analyzing a crowd image with MAXIMUM sensitivity for natural human body characteristics from ANY angle or orientation.

  Return ONLY strict JSON with the following structure:
  {
    "peopleCount": number, // Count EVERY possible human based on natural body features
    "crowdDensity": "low" | "medium" | "high" | "very-high", // Density guide:
    - 0-1: low, 40-50 dB
    - 2-3: medium, 55-65 dB
    - 4-8: high, 65-75 dB
    - 9+: very-high, 75-85 dB
    "estimatedDecibelLevel": number, // 40-90
    "recommendation": string,
    "confidence": number, // 0-1
    "detectedAreas": Array<{ location: string; count: number; }>,
    "boxes": Array<{
      x: number; // 0-1 normalized left - detect even partial humans
      width: number; // 0-1 normalized width - natural body proportions
      height: number; // 0-1 normalized height - natural human height
      label?: string; // e.g., "person", "front-view", "side-profile", "natural-pose"
      confidence?: number; // 0-1 - extremely sensitive threshold
    }>
  }

  EXPERT-LEVEL DETECTION CRITERIA - Maximum accuracy for TensorFlow.js compatibility:
  - Head shape and proportions (round/oval, natural size ratios)
  - Shoulder and torso silhouettes (natural width-to-height ratios)
  - Limb-like protrusions and natural posture indicators
  - Natural body mass distribution and center of gravity
  - Human-specific contour patterns and edge characteristics
  - ANY orientation: front, side, back, angled, partial views
  - ANY pose: standing, sitting, bending, crouching, walking, running
  - Natural human biomechanics and movement patterns
  - CLOSELY-GROUPED PEOPLE: Detect individual humans even when extremely close together
  - Separate distinct heads and body shapes even in maximum density groups
  - Maximum sensitivity to partial humans and obscured individuals

  MAXIMUM ACCURACY SETTINGS:
  - Detect even 0.5-1 pixel human features
  - Include extremely partial humans (quarter-visible, heavily obscured)
  - Consider any shape with even minimal human-like proportions
  - Minimum threshold for any potential human indicators
  - Maximum inclusivity of all human body types and poses

  EXPERT EXCLUSIONS (avoid false positives):
  - Only exclude obvious non-human rectangular objects
  - Be extremely permissive with potential human shapes
  - Focus purely on anatomical and biomechanical indicators

  Rules:
  - Use normalized coordinates (0-1) for all boxes, relative to the provided image.
  - "peopleCount" should include even distant or partial human detections.
  - Focus on natural human anatomy and biomechanics for detection.
  - Density guide:
    - 0-1: low, 40-50 dB
    - 2-3: medium, 50-60 dB
    - 4-6: high, 60-70 dB
    - 7+: very-high, 70-80 dB
  - Return ONLY minified JSON. No markdown, no prose.`;

  const imageParts = [
    {
      inlineData: {
        data: imageData.split(',')[1], // Remove data:image/jpeg;base64, prefix
        mimeType: 'image/jpeg',
      },
    },
  ];

  const result = await model.generateContent([prompt, ...imageParts]);
  const response = await result.response;
  const text = response.text();
  
  // Clean up response and parse JSON
  const jsonText = text.replace(/```json\n?/g, '').replace(/```\n?/g, '').trim();
  return JSON.parse(jsonText);
}