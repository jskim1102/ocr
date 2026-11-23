import { useEffect, useRef, useState } from "react";
import { copyText } from "./copyText.js";
import { sampleBlocks } from "./sampleBlocks.js";
import "./app.css";

function Stage({ src, width, height, blocks }) {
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
      <div className="stage">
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
  const [view, setView] = useState({});

  useEffect(() => {
    let currentUrl;
    function releaseImage() {
      if (currentUrl) URL.revokeObjectURL(currentUrl);
      currentUrl = undefined;
    }
    async function paste(event) {
      const item = Array.from(event.clipboardData?.items ?? []).find(
        (item) => item.kind === "file" && item.type.startsWith("image/"),
      );
      releaseImage();
      const file = item?.getAsFile();
      if (!file) {
        setView({ error: "붙여 넣은 것이 이미지가 아닙니다. 이미지를 복사한 뒤 다시 붙여 넣으세요." });
        return;
      }
      event.preventDefault();
      setView({});
      const src = URL.createObjectURL(file);
      currentUrl = src;
      const image = new Image();
      image.src = src;
      try {
        await image.decode();
      } catch {
        if (currentUrl === src) {
          releaseImage();
          setView({ error: "이미지를 읽을 수 없습니다. 다른 이미지를 붙여 넣으세요." });
        }
        return;
      }
      if (currentUrl !== src) return;
      const { naturalWidth: width, naturalHeight: height } = image;
      setView({ src, width, height, blocks: sampleBlocks(width, height) });
    }
    window.addEventListener("paste", paste);
    return () => {
      window.removeEventListener("paste", paste);
      releaseImage();
    };
  }, []);

  return (
    <>
      <a className="skip" href="#main">본문으로 건너뛰기</a>
      <header>
        <h1>OCR</h1>
        <p className="status" role="status">
          {view.src && `덩어리 ${view.blocks.length}개 · 누르면 그 글만 복사됩니다`}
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
