import { useEffect, useRef, useState } from "react";
import { NOT_IMAGE, recognize } from "./api.js";
import { copyText } from "./copyText.js";
import "./app.css";

function Stage({ phase, src, width, height, blocks = [] }) {
  const [feedback, setFeedback] = useState(null);
  const timer = useRef();
  const latestCopy = useRef(0);

  useEffect(() => () => {
    latestCopy.current++;
    clearTimeout(timer.current);
  }, []);

  async function copyBlock(index, text) {
    const attempt = ++latestCopy.current;
    clearTimeout(timer.current);
    setFeedback(null);
    const ok = await copyText(text);
    if (attempt !== latestCopy.current) return;
    setFeedback({ index, ok });
    timer.current = setTimeout(() => setFeedback(null), 1500);
  }

  return (
    <>
      <div className="stage" aria-busy={phase === "loading"}>
        <img src={src} width={width} height={height} alt="붙여 넣은 이미지" />
        {blocks.map(({ text, box: [x1, y1, x2, y2] }, index) => (
          <button
            key={index}
            type="button"
            className="block"
            aria-label={`덩어리 ${index + 1} 복사: ${text.slice(0, 40)}`}
            data-copy={feedback?.index === index ? (feedback.ok ? "ok" : "fail") : undefined}
            style={{
              left: `${x1 / width * 100}%`,
              top: `${y1 / height * 100}%`,
              width: `${(x2 - x1) / width * 100}%`,
              height: `${(y2 - y1) / height * 100}%`,
            }}
            onClick={() => copyBlock(index, text)}
          />
        ))}
      </div>
      <p className="sr-only" aria-live="polite">
        {feedback && (feedback.ok ? "복사됨" : "복사하지 못했습니다")}
      </p>
    </>
  );
}

export default function App() {
  const [view, setView] = useState({ phase: "empty" });
  const [gpu, setGpu] = useState("");
  useEffect(() => {
    if (view.phase !== "loading" && view.phase !== "result") return;
    const controller = new AbortController();
    const { signal } = controller;
    async function refresh() {
      try {
        const response = await fetch("/api/health", { signal });
        const state = response.ok ? await response.json() : {};
        if (!signal.aborted) setGpu(state.gpu_status || "");
      } catch {
        if (!signal.aborted) setGpu("");
      }
    }
    void refresh();
    const timer = setInterval(refresh, view.phase === "loading" ? 1000 : 5000);
    return () => {
      controller.abort();
      clearInterval(timer);
    };
  }, [view.phase]);

  useEffect(() => {
    let currentUrl;
    let controller;
    function clearPaste() {
      controller?.abort();
      if (currentUrl) URL.revokeObjectURL(currentUrl);
      currentUrl = undefined;
    }
    async function paste(event) {
      clearPaste();
      const item = Array.from(event.clipboardData?.items ?? []).find(
        (item) => item.kind === "file" && item.type.startsWith("image/"),
      );
      const file = item?.getAsFile();
      if (!file) {
        setView({ phase: "error", error: NOT_IMAGE });
        return;
      }
      event.preventDefault();
      const src = URL.createObjectURL(file);
      currentUrl = src;
      controller = new AbortController();
      const { signal } = controller;
      setView({ phase: "loading", src });
      try {
        const { width, height, blocks } = await recognize(file, signal);
        if (!signal.aborted) setView({ phase: "result", src, width, height, blocks });
      } catch (error) {
        if (signal.aborted) return;
        clearPaste();
        setView({ phase: "error", error: error.message });
      }
    }
    window.addEventListener("paste", paste);
    return () => {
      window.removeEventListener("paste", paste);
      clearPaste();
    };
  }, []);

  return (
    <>
      <a className="skip" href="#main">본문으로 건너뛰기</a>
      <header>
        <h1>OCR</h1>
        <p className="status" role="status">
          {view.phase === "loading" && <><progress aria-label="인식 중" />
            {gpu.includes("대기") ? gpu : (gpu ? gpu + " · " : "") + "인식 중…"}</>}
          {view.phase === "result" && gpu && !gpu.includes("대기") && gpu + " · "}
          {view.phase === "result" && (view.blocks.length
            ? `덩어리 ${view.blocks.length}개 · 누르면 그 글만 복사됩니다`
            : "글자를 찾지 못했습니다")}
        </p>
      </header>
      <main id="main">
        {view.src ? <Stage key={view.src} {...view} /> : (
          <section className="intro">
            {view.error && <p className="error" role="alert">{view.error}</p>}
            <p className="hint"><kbd>Ctrl</kbd> + <kbd>V</kbd> 로 이미지를 붙여 넣으세요</p>
            <p className="sub">Mac 은 <kbd>⌘</kbd> + <kbd>V</kbd></p>
          </section>
        )}
      </main>
    </>
  );
}
