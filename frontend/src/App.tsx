import { useMemo, useState } from "react";
import {
  Bar,
  BarChart,
  Cell,
  Legend,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { classifyCsv, classifyTexts, type ClassifyResponse } from "./api";

const SAMPLE = [
  "Hey — can you send the report by EOD? Thanks.",
  "CONGRATULATIONS!!! You WON $1,000,000!!! Click here NOW!!!",
  "Your order has shipped. Track it in your account.",
];

const COLORS = { ham: "#38bdf8", spam: "#f97316" };

export default function App() {
  const [input, setInput] = useState(SAMPLE.join("\n\n"));
  const [data, setData] = useState<ClassifyResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const pieData = useMemo(() => {
    if (!data) return [];
    return [
      { name: "Ham", value: data.summary.ham, key: "ham" },
      { name: "Spam", value: data.summary.spam, key: "spam" },
    ].filter((d) => d.value > 0);
  }, [data]);

  const barData = useMemo(() => {
    if (!data) return [];
    return [
      { name: "Ham", count: data.summary.ham },
      { name: "Spam", count: data.summary.spam },
    ];
  }, [data]);

  async function runClassify(texts: string[]) {
    setLoading(true);
    setError(null);
    try {
      setData(await classifyTexts(texts));
    } catch (e) {
      setError(e instanceof Error ? e.message : "Classification failed");
    } finally {
      setLoading(false);
    }
  }

  function handleClassify() {
    const blocks = input.split(/\n\s*\n/).map((t) => t.trim()).filter(Boolean);
    if (!blocks.length) {
      setError("Paste at least one email (separate emails with a blank line).");
      return;
    }
    runClassify(blocks);
  }

  async function handleCsv(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (!file) return;
    setLoading(true);
    setError(null);
    try {
      const res = await classifyCsv(file);
      setData(res);
      setInput(res.results.map((r) => r.text).join("\n\n"));
    } catch (err) {
      setError(err instanceof Error ? err.message : "CSV failed");
    } finally {
      setLoading(false);
      e.target.value = "";
    }
  }

  return (
    <div className="layout">
      <header>
        <h1>Spam Mail Classifier</h1>
        <p>Classify emails as ham (legitimate) or spam using TF-IDF + Naive Bayes.</p>
      </header>

      <section className="panel">
        <h2>Email input</h2>
        <p className="hint">One email per block. Separate multiple emails with a blank line.</p>
        <textarea
          value={input}
          onChange={(e) => setInput(e.target.value)}
          rows={10}
          placeholder="Paste email body here..."
        />
        <div className="actions">
          <button type="button" onClick={handleClassify} disabled={loading}>
            {loading ? "Classifying…" : "Classify"}
          </button>
          <label className="file-btn">
            Upload CSV
            <input type="file" accept=".csv" onChange={handleCsv} hidden />
          </label>
        </div>
        {error && <p className="error">{error}</p>}
      </section>

      {data && (
        <>
          <section className="stats">
            <div className="stat-card">
              <span className="label">Total</span>
              <strong>{data.summary.total}</strong>
            </div>
            <div className="stat-card ham">
              <span className="label">Ham</span>
              <strong>
                {data.summary.ham} ({data.summary.ham_pct}%)
              </strong>
            </div>
            <div className="stat-card spam">
              <span className="label">Spam</span>
              <strong>
                {data.summary.spam} ({data.summary.spam_pct}%)
              </strong>
            </div>
          </section>

          <section className="charts">
            <div className="chart-box">
              <h3>Share (pie)</h3>
              <ResponsiveContainer width="100%" height={240}>
                <PieChart>
                  <Pie
                    data={pieData}
                    dataKey="value"
                    nameKey="name"
                    cx="50%"
                    cy="50%"
                    outerRadius={85}
                    label={({ name, percent }) =>
                      `${name} ${(percent * 100).toFixed(0)}%`
                    }
                  >
                    {pieData.map((entry) => (
                      <Cell key={entry.key} fill={COLORS[entry.key as keyof typeof COLORS]} />
                    ))}
                  </Pie>
                  <Tooltip />
                  <Legend />
                </PieChart>
              </ResponsiveContainer>
            </div>
            <div className="chart-box">
              <h3>Count (bar)</h3>
              <ResponsiveContainer width="100%" height={240}>
                <BarChart data={barData}>
                  <XAxis dataKey="name" stroke="#94a3b8" />
                  <YAxis allowDecimals={false} stroke="#94a3b8" />
                  <Tooltip />
                  <Bar dataKey="count" radius={[6, 6, 0, 0]}>
                    {barData.map((_, i) => (
                      <Cell key={i} fill={i === 0 ? COLORS.ham : COLORS.spam} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </section>

          <section className="panel">
            <h2>Results</h2>
            <table>
              <thead>
                <tr>
                  <th>Email</th>
                  <th>Label</th>
                  <th>Certainty</th>
                </tr>
              </thead>
              <tbody>
                {data.results.map((r, i) => (
                  <tr key={i} className={r.label}>
                    <td className="email-cell">{r.text}</td>
                    <td>
                      <span className={`badge ${r.label}`}>
                        {r.label === "spam" ? "Spam" : "Ham"}
                      </span>
                    </td>
                    <td>
                      {r.confidence != null ? (
                        <span>
                          {(r.confidence * 100).toFixed(1)}%
                          {r.source === "rule" ? " (rule)" : " (model)"}
                        </span>
                      ) : (
                        "—"
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </section>
        </>
      )}

      <style>{`
        .layout { max-width: 1100px; margin: 0 auto; padding: 2rem 1.5rem 3rem; }
        header h1 { margin: 0 0 0.25rem; font-size: 1.75rem; }
        header p { margin: 0; color: #94a3b8; }
        .panel {
          background: #141c2b;
          border: 1px solid #243044;
          border-radius: 12px;
          padding: 1.25rem;
          margin-top: 1.5rem;
        }
        .panel h2 { margin: 0 0 0.75rem; font-size: 1.1rem; }
        .hint { color: #94a3b8; font-size: 0.9rem; margin: 0 0 0.75rem; }
        textarea {
          width: 100%;
          background: #0c1220;
          border: 1px solid #334155;
          border-radius: 8px;
          color: inherit;
          padding: 0.75rem;
          resize: vertical;
        }
        .actions { display: flex; gap: 0.75rem; margin-top: 0.75rem; flex-wrap: wrap; }
        button, .file-btn {
          background: #2563eb;
          color: #fff;
          border: none;
          border-radius: 8px;
          padding: 0.5rem 1rem;
        }
        button:disabled { opacity: 0.6; }
        .file-btn { display: inline-block; background: #475569; }
        .error { color: #fb923c; margin-top: 0.75rem; }
        .stats {
          display: grid;
          grid-template-columns: repeat(auto-fit, minmax(140px, 1fr));
          gap: 1rem;
          margin-top: 1.5rem;
        }
        .stat-card {
          background: #141c2b;
          border: 1px solid #243044;
          border-radius: 12px;
          padding: 1rem;
        }
        .stat-card .label { display: block; color: #94a3b8; font-size: 0.85rem; }
        .stat-card strong { font-size: 1.35rem; }
        .stat-card.ham strong { color: #38bdf8; }
        .stat-card.spam strong { color: #f97316; }
        .charts {
          display: grid;
          grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
          gap: 1rem;
          margin-top: 1rem;
        }
        .chart-box {
          background: #141c2b;
          border: 1px solid #243044;
          border-radius: 12px;
          padding: 1rem;
        }
        .chart-box h3 { margin: 0 0 0.5rem; font-size: 1rem; color: #cbd5e1; }
        table { width: 100%; border-collapse: collapse; font-size: 0.9rem; }
        th, td { text-align: left; padding: 0.5rem 0.6rem; border-bottom: 1px solid #243044; vertical-align: top; }
        th { color: #94a3b8; font-weight: 600; }
        .email-cell { max-width: 520px; white-space: pre-wrap; word-break: break-word; }
        .badge {
          display: inline-block;
          padding: 0.15rem 0.5rem;
          border-radius: 999px;
          font-size: 0.8rem;
        }
        .badge.ham { background: #0c4a6e; color: #7dd3fc; }
        .badge.spam { background: #7c2d12; color: #fdba74; }
      `}</style>
    </div>
  );
}
