import GeminiCrowdAnalyzer from '@/components/gemini-crowd-analyser';

export default function Home() {
  return (
    <main className="min-h-screen bg-gradient-to-b from-blue-50 to-white">
      <div className="mx-auto px-4 py-8 max-w-none">
        <h1 className="text-4xl font-bold text-center mb-2">
          🧠 NeuroNav Crowd Analyzer
        </h1>
        <p className="text-center text-gray-600 mb-8">
          AI-powered crowd detection for neurodivergent navigation
        </p>
        
        <GeminiCrowdAnalyzer />
      </div>
    </main>
  );
}