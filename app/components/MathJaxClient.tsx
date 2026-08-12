"use client";

import { useEffect } from "react";
import { usePathname } from "next/navigation";

type MathJaxWindow = Window & {
  MathJax?: {
    tex?: Record<string, unknown>;
    options?: Record<string, unknown>;
    startup?: Record<string, unknown>;
    typesetClear?: () => void;
    typesetPromise?: () => Promise<void>;
  };
};

const mathJaxConfig = {
  tex: {
    inlineMath: [
      ["$", "$"],
      ["\\(", "\\)"],
    ],
    displayMath: [
      ["$$", "$$"],
      ["\\[", "\\]"],
    ],
    processEscapes: true,
  },
  options: {
    skipHtmlTags: ["script", "noscript", "style", "textarea", "pre", "code"],
  },
  startup: { typeset: false },
};

export function MathJaxClient() {
  const pathname = usePathname();

  useEffect(() => {
    const mathWindow = window as MathJaxWindow;

    async function typeset() {
      if (mathWindow.MathJax?.typesetPromise) {
        mathWindow.MathJax.typesetClear?.();
        await mathWindow.MathJax.typesetPromise();
        return;
      }

      mathWindow.MathJax = mathJaxConfig;
      const existing = document.getElementById("mathjax-runtime") as HTMLScriptElement | null;
      if (existing) return;

      const script = document.createElement("script");
      script.id = "mathjax-runtime";
      script.src = "https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-chtml.js";
      script.async = true;
      script.onload = () => {
        void mathWindow.MathJax?.typesetPromise?.();
      };
      document.head.appendChild(script);
    }

    void typeset();
  }, [pathname]);

  return null;
}

