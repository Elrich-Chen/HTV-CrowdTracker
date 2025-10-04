import { NextRequest, NextResponse } from 'next/server';
import { analyzeCrowdImage } from '@/lib/gemini';
import { AnalysisResponse } from '@/types/crowd';

export async function POST(request: NextRequest) {
  try {
    const { image } = await request.json();

    if (!image) {
      return NextResponse.json(
        { success: false, error: 'No image provided' } as AnalysisResponse,
        { status: 400 }
      );
    }

    const analysis = await analyzeCrowdImage(image);

    return NextResponse.json({
      success: true,
      data: analysis,
    } as AnalysisResponse);
  } catch (error) {
    console.error('Analysis error:', error);
    return NextResponse.json(
      {
        success: false,
        error: error instanceof Error ? error.message : 'Analysis failed',
      } as AnalysisResponse,
      { status: 500 }
    );
  }
}