"use client";

import { useEffect, useRef, useState } from "react";
import type { TocItem } from "./MarkdownArticle";

export function ArticleToc({ items }: { items: TocItem[] }) {
  const [activeId, setActiveId] = useState(items[0]?.id ?? "");
  const asideRef = useRef<HTMLElement>(null);

  useEffect(() => {
    const headings = items
      .map((item) => document.getElementById(item.id))
      .filter((heading): heading is HTMLElement => Boolean(heading));

    if (!headings.length) return;

    let animationFrame = 0;
    const updateActiveHeading = () => {
      cancelAnimationFrame(animationFrame);
      animationFrame = requestAnimationFrame(() => {
        const readingLine = 120;
        let nextId = headings[0].id;

        for (const heading of headings) {
          if (heading.getBoundingClientRect().top > readingLine) break;
          nextId = heading.id;
        }

        const reachedPageEnd =
          window.innerHeight + window.scrollY >=
          document.documentElement.scrollHeight - 2;
        if (reachedPageEnd) nextId = headings.at(-1)?.id ?? nextId;

        setActiveId((currentId) => (currentId === nextId ? currentId : nextId));
      });
    };

    updateActiveHeading();
    window.addEventListener("scroll", updateActiveHeading, { passive: true });
    window.addEventListener("resize", updateActiveHeading);
    window.addEventListener("hashchange", updateActiveHeading);

    return () => {
      cancelAnimationFrame(animationFrame);
      window.removeEventListener("scroll", updateActiveHeading);
      window.removeEventListener("resize", updateActiveHeading);
      window.removeEventListener("hashchange", updateActiveHeading);
    };
  }, [items]);

  useEffect(() => {
    const container = asideRef.current;
    const activeLink = container?.querySelector<HTMLElement>(
      `a[href="#${CSS.escape(activeId)}"]`,
    );
    if (!container || !activeLink) return;

    const containerRect = container.getBoundingClientRect();
    const linkRect = activeLink.getBoundingClientRect();
    if (linkRect.top < containerRect.top) {
      container.scrollTop -= containerRect.top - linkRect.top;
    } else if (linkRect.bottom > containerRect.bottom) {
      container.scrollTop += linkRect.bottom - containerRect.bottom;
    }
  }, [activeId]);

  return (
    <aside className="article-toc" ref={asideRef}>
      <p>On this page</p>
      <nav aria-label="Article table of contents">
        {items.map((item) => {
          const isActive = item.id === activeId;
          return (
            <a
              key={item.id}
              className={`toc-level-${item.level}${isActive ? " is-active" : ""}`}
              href={`#${item.id}`}
              aria-current={isActive ? "location" : undefined}
              onClick={() => setActiveId(item.id)}
            >
              {item.text}
            </a>
          );
        })}
      </nav>
    </aside>
  );
}
