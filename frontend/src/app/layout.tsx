import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "chatdocs — AI 文档问答",
  description: "上传文档，基于 RAG 的智能问答系统",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="zh-CN">
      <body>{children}</body>
    </html>
  );
}
