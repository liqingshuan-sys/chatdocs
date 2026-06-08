const API = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

/* ---------- Document API ---------- */

export interface DocInfo {
  id: string;
  filename: string;
  chunk_count: number;
}

export async function uploadDoc(file: File): Promise<DocInfo> {
  const form = new FormData();
  form.append("file", file);
  const res = await fetch(`${API}/api/documents/upload`, { method: "POST", body: form });
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

export async function listDocs(): Promise<DocInfo[]> {
  const res = await fetch(`${API}/api/documents`);
  return res.json();
}

export async function deleteDoc(id: string): Promise<void> {
  await fetch(`${API}/api/documents/${id}`, { method: "DELETE" });
}

/* ---------- Chat (SSE) ---------- */

export interface ChatEvent {
  type: "start" | "token" | "done" | "error";
  content?: string;
}

export async function* chatStream(query: string): AsyncGenerator<ChatEvent> {
  const res = await fetch(`${API}/api/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ query }),
  });
  if (!res.ok) throw new Error(await res.text());

  const reader = res.body!.getReader();
  const dec = new TextDecoder();
  let buf = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buf += dec.decode(value, { stream: true });

    const lines = buf.split("\n");
    buf = lines.pop() || "";

    for (const line of lines) {
      const m = line.match(/^data:\s*(.*)/);
      if (m) {
        const ev: ChatEvent = JSON.parse(m[1]);
        yield ev;
      }
    }
  }
}
