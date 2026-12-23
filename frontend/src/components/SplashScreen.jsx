import { useEffect, useMemo, useState } from "react";
import BrandMark from "./BrandMark";

const GREETINGS = [
  { word: "Hello", roman: "Hello", lang: "English", code: "en" },
  { word: "नमस्ते", roman: "Namaste", lang: "हिन्दी", code: "hi" },
  { word: "नमस्कार", roman: "Namaskar", lang: "मराठी", code: "mr" },
  { word: "নমস্কার", roman: "Nomoshkar", lang: "বাংলা", code: "bn" },
  { word: "வணக்கம்", roman: "Vanakkam", lang: "தமிழ்", code: "ta" },
  { word: "నమస్కారం", roman: "Namaskaram", lang: "తెలుగు", code: "te" },
  { word: "ನಮಸ್ಕಾರ", roman: "Namaskara", lang: "ಕನ್ನಡ", code: "kn" },
  { word: "നമസ്കാരം", roman: "Namaskaram", lang: "മലയാളം", code: "ml" },
  { word: "નમસ્તે", roman: "Namaste", lang: "ગુજરાતી", code: "gu" },
  { word: "ਸਤ ਸ੍ਰੀ ਅਕਾਲ", roman: "Sat Sri Akal", lang: "ਪੰਜਾਬੀ", code: "pa" },
  { word: "ନମସ୍କାର", roman: "Namaskara", lang: "ଓଡ଼ିଆ", code: "or" },
  { word: "السَّلامُ عَلَيْكُم", roman: "Assalamualaikum", lang: "اردو", code: "ur", rtl: true },
];

const STEP_MS = 260;
const EXIT_MS = 420;
const REDUCED_MS = 900;
const REDUCED_EXIT_MS = 180;

export default function SplashScreen({ onDone }) {
  const [index, setIndex] = useState(0);
  const [leaving, setLeaving] = useState(false);
  const reducedMotion = useMemo(
    () => window.matchMedia?.("(prefers-reduced-motion: reduce)").matches ?? false,
    [],
  );
  const total = reducedMotion ? REDUCED_MS : GREETINGS.length * STEP_MS;
  const greeting = reducedMotion ? GREETINGS[0] : GREETINGS[index];

  useEffect(() => {
    const previousOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    return () => {
      document.body.style.overflow = previousOverflow;
    };
  }, []);

  useEffect(() => {
    let intervalId = null;
    if (!reducedMotion) {
      intervalId = window.setInterval(() => {
        setIndex((current) => Math.min(current + 1, GREETINGS.length - 1));
      }, STEP_MS);
    }
    const exitDelay = reducedMotion ? REDUCED_EXIT_MS : EXIT_MS;
    const leaveId = window.setTimeout(() => setLeaving(true), total - 100);
    const doneId = window.setTimeout(onDone, total - 100 + exitDelay);
    return () => {
      if (intervalId !== null) window.clearInterval(intervalId);
      window.clearTimeout(leaveId);
      window.clearTimeout(doneId);
    };
  }, [onDone, reducedMotion, total]);

  return (
    <div className={`splash ${leaving ? "is-leaving" : ""}`}>
      <p className="sr-only" role="status">
        Loading Planever.ai
      </p>
      <div className="splash-stage" aria-hidden="true">
        <div
          className="splash-greeting"
          key={reducedMotion ? "reduced" : index}
          lang={greeting.code}
          dir={greeting.rtl ? "rtl" : "ltr"}
        >
          <span className="splash-word">{greeting.word}</span>
          <span className="splash-roman" lang="en" dir="ltr">
            {greeting.roman}
          </span>
          <span className="splash-lang">{greeting.lang}</span>
        </div>
      </div>
      <div className="splash-footer" aria-hidden="true">
        <span className="splash-brand">
          <BrandMark />
          Planever.ai
        </span>
        <span className="splash-track">
          <span
            className="splash-progress"
            style={{ "--splash-total": `${total}ms` }}
          />
        </span>
      </div>
    </div>
  );
}
