"use client";

import { useState, useRef, useEffect } from "react";
import { chatStream, listDocs, uploadDoc, deleteDoc, DocInfo } from "@/lib/api";

export default function Home() {
  const [docs, setDocs] = useState<DocInfo[]>([]);
  const [messages, setMessages] = useState<{ role: "user" | "assistant"; text: string }[]>([]);
  const [query, setQuery] = useState("");
  const [streaming, setStreaming] = useState(false);
  const [uploading, setUploading] = useState(false);
  const bottomRef = useRef<HTMLDivElement>(null);

  useEffect(() => { loadDocs(); }, []);

  async function loadDocs() {
    try { setDocs(await listDocs()); }
    catch { /* backend not ready */ }
  }

  async function handleUpload(file: File) {
    setUploading(true);
    try {
      await uploadDoc(file);
      await loadDocs();
    } catch (e) {
      alert("上传失败: " + e);
    } finally {
      setUploading(false);
    }
  }

  async function handleDelete(id: string) {
    await deleteDoc(id);
    await loadDocs();
  }

  async function handleSend() {
    const q = query.trim();
    if (!q || streaming) return;
    setQuery("");
    setMessages((m) => [...m, { role: "user", text: q }]);
    setStreaming(true);
    setMessages((m) => [...m, { role: "assistant", text: "" }]);

    let full = "";
    try {
      for await (const ev of chatStream(q)) {
        if (ev.type === "token" && ev.content) {
          full += ev.content;
          setMessages((m) => {
            const copy = [...m];
            copy[copy.length - 1] = { role: "assistant", text: full };
            return copy;
          });
        }
      }
    } catch {
      setMessages((m) => {
        const copy = [...m];
        copy[copy.length - 1] = { role: "assistant", text: "⚠️ 连接失败，请检查后端是否启动。" };
        return copy;
      });
    } finally {
      setStreaming(false);
    }
  }

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  return (
    <div className="flex h-screen">
      {/* SIDEBAR */}
      <aside className="w-72 border-r p-4 flex flex-col gap-3 shrink-0" style={{ borderColor: "var(--border)", background: "var(--surface)" }}>
        <h1 className="text-lg font-bold flex items-center gap-2">📄 chatdocs</h1>
        <p className="text-xs" style={{ color: "var(--text-dim)" }}>上传文档 → AI 基于内容回答</p>

        <label className="flex items-center justify-center gap-2 rounded-lg p-3 cursor-pointer text-sm font-medium
                        transition" style={{ background: "var(--accent)", color: "#fff" }}>
          <span>{uploading ? "上传中…" : "+ 上传文档"}</span>
          <input type="file" className="hidden" accept=".txt,.md,.py,.js,.ts,.json,.csv,.html" disabled={uploading}
                 onChange={(e) => { const f = e.target.files?.[0]; if (f) handleUpload(f); e.target.value = ""; }} />
        </label>

        <div className="flex-1 overflow-y-auto space-y-2">
          {docs.length === 0 && <p className="text-xs" style={{ color: "var(--text-dim)" }}>暂无文档</p>}
          {docs.map((d) => (
            <div key={d.id} className="flex items-center justify-between rounded p-2 text-sm"
                 style={{ background: "var(--bg)" }}>
              <span className="truncate">{d.filename}</span>
              <button className="text-xs opacity-60 hover:opacity-100" style={{ color: "#ef4444" }}
                      onClick={() => handleDelete(d.id)}>✕</button>
            </div>
          ))}
        </div>
      </aside>

      {/* CHAT */}
      <main className="flex-1 flex flex-col">
        <div className="flex-1 overflow-y-auto p-6 space-y-4">
          {messages.length === 0 && (
            <div className="text-center mt-24" style={{ color: "var(--text-dim)" }}>
              <p className="text-4xl mb-4">📚</p>
              <p>上传文档到左侧，然后开始提问</p>
            </div>
          )}
          {messages.map((m, i) => (
            <div key={i} className={`flex ${m.role === "user" ? "justify-end" : "justify-start"}`}>
              <div className={`max-w-[70%] rounded-2xl px-4 py-3 text-sm leading-relaxed whitespace-pre-wrap
                ${m.role === "user"
                  ? "" : ""}`}
                style={m.role === "user"
                  ? { background: "var(--accent)", color: "#fff" }
                  : { background: "var(--surface)", border: "1px solid var(--border)" }}>
                {m.text || (streaming && i === messages.length - 1 ? "思考中…" : "")}
              </div>
            </div>
          ))}
          <div ref={bottomRef} />
        </div>

        {/* INPUT */}
        <div className="border-t p-4" style={{ borderColor: "var(--border)" }}>
          <div className="flex gap-3 max-w-4xl mx-auto">
            <input
              className="flex-1 rounded-xl px-4 py-3 text-sm outline-none"
              style={{ background: "var(--surface)", border: "1px solid var(--border)" }}
              placeholder="输入问题…"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              onKeyDown={(e) => e.key === "Enter" && !e.shiftKey && handleSend()}
              disabled={streaming}
            />
            <button
              className="rounded-xl px-5 py-3 text-sm font-medium transition disabled:opacity-40"
              style={{ background: "var(--accent)", color: "#fff" }}
              onClick={handleSend}
              disabled={streaming || !query.trim()}>
              发送
            </button>
          </div>
        </div>
      </main>
    </div>
  );
}
