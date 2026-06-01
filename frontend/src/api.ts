export type ClassifyResult = {
  text: string;
  text_normalized?: string;
  label: string;
  confidence: number | null;
  model_confidence?: number | null;
  source?: "model" | "rule";
};

export type Summary = {
  total: number;
  ham: number;
  spam: number;
  ham_pct: number;
  spam_pct: number;
};

export type ClassifyResponse = {
  results: ClassifyResult[];
  summary: Summary;
};

export async function classifyTexts(texts: string[]): Promise<ClassifyResponse> {
  const res = await fetch("/api/classify", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ texts }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail ?? res.statusText);
  }
  return res.json();
}

export async function classifyCsv(file: File): Promise<ClassifyResponse> {
  const form = new FormData();
  form.append("file", file);
  const res = await fetch("/api/classify/csv", {
    method: "POST",
    body: form,
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail ?? res.statusText);
  }
  return res.json();
}
