import type { ReactNode } from "react";

export type TocItem = {
  id: string;
  text: string;
  level: number;
};

function escapeHtml(value: string) {
  return value
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function safeUrl(value: string) {
  if (
    value.startsWith("https://") ||
    value.startsWith("http://") ||
    value.startsWith("mailto:") ||
    value.startsWith("#") ||
    value.startsWith("/")
  ) {
    return value;
  }
  return "#";
}

function inlineHtml(value: string) {
  let html = escapeHtml(value);
  html = html.replace(/`([^`]+)`/g, "<code>$1</code>");
  html = html.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  html = html.replace(
    /\[([^\]]+)]\(([^)]+)\)/g,
    (_match, label: string, href: string) => {
      const url = safeUrl(href.replaceAll("&amp;", "&"));
      const external = url.startsWith("http");
      return `<a href="${escapeHtml(url)}"${external ? ' target="_blank" rel="noreferrer"' : ""}>${label}${external ? '<span class="external-mark">↗</span>' : ""}</a>`;
    },
  );
  return html;
}

function slugify(value: string) {
  return value
    .toLowerCase()
    .replace(/[`*_~]/g, "")
    .replace(/[^\p{Letter}\p{Number}]+/gu, "-")
    .replace(/^-|-$/g, "");
}

function stripSourceToc(markdown: string) {
  const lines = markdown.replaceAll("\r\n", "\n").split("\n");
  const result: string[] = [];
  let skippingToc = false;
  let removedTitle = false;

  for (const line of lines) {
    if (!removedTitle && line.startsWith("# ")) {
      removedTitle = true;
      continue;
    }
    if (line.trim() === "## 目录") {
      skippingToc = true;
      continue;
    }
    if (skippingToc && line.trim() === "---") {
      skippingToc = false;
      continue;
    }
    if (!skippingToc) result.push(line);
  }
  return result;
}

function splitTableRow(line: string) {
  return line
    .trim()
    .replace(/^\|/, "")
    .replace(/\|$/, "")
    .split("|")
    .map((cell) => cell.trim());
}

function isTableSeparator(line: string) {
  return splitTableRow(line).every((cell) => /^:?-{3,}:?$/.test(cell));
}

function isBlockStart(line: string, nextLine = "") {
  const trimmed = line.trim();
  return (
    trimmed === "" ||
    /^#{2,6}\s/.test(line) ||
    /^```/.test(line) ||
    trimmed === "$$" ||
    trimmed === "---" ||
    /^>/.test(line) ||
    /^[-*]\s+/.test(line) ||
    /^\d+\.\s+/.test(line) ||
    /^!\[[^\]]*]\([^)]+\)$/.test(trimmed) ||
    (trimmed.startsWith("|") && nextLine.trim().startsWith("|"))
  );
}

export function parseMarkdown(markdown: string, assetBase: string) {
  const lines = stripSourceToc(markdown);
  const content: ReactNode[] = [];
  const toc: TocItem[] = [];
  const slugCounts = new Map<string, number>();
  let index = 0;
  let key = 0;

  while (index < lines.length) {
    const line = lines[index];
    const trimmed = line.trim();
    const nextLine = lines[index + 1] ?? "";

    if (!trimmed) {
      index += 1;
      continue;
    }

    const heading = /^(#{2,6})\s+(.+)$/.exec(line);
    if (heading) {
      const sourceLevel = heading[1].length;
      const level = Math.min(sourceLevel, 4);
      const text = heading[2].replace(/[*`]/g, "");
      const base = slugify(text) || `section-${key}`;
      const count = slugCounts.get(base) ?? 0;
      slugCounts.set(base, count + 1);
      const id = count ? `${base}-${count + 1}` : base;
      toc.push({ id, text, level: sourceLevel });
      const Tag = `h${level}` as "h2" | "h3" | "h4";
      content.push(
        <Tag key={key++} id={id}>
          <a className="heading-anchor" href={`#${id}`} aria-label={`Link to section: ${text}`}>
            #
          </a>
          <span dangerouslySetInnerHTML={{ __html: inlineHtml(heading[2]) }} />
        </Tag>,
      );
      index += 1;
      continue;
    }

    if (trimmed === "---") {
      content.push(<hr key={key++} />);
      index += 1;
      continue;
    }

    if (line.startsWith("```")) {
      const language = line.slice(3).trim();
      const code: string[] = [];
      index += 1;
      while (index < lines.length && !lines[index].startsWith("```")) {
        code.push(lines[index]);
        index += 1;
      }
      index += 1;
      content.push(
        <div className="code-block" key={key++}>
          {language && <span className="code-language">{language}</span>}
          <pre>
            <code>{code.join("\n")}</code>
          </pre>
        </div>,
      );
      continue;
    }

    if (trimmed === "$$") {
      const math: string[] = [];
      index += 1;
      while (index < lines.length && lines[index].trim() !== "$$") {
        math.push(lines[index]);
        index += 1;
      }
      index += 1;
      content.push(
        <div className="math-block" key={key++}>{`\\[${math.join("\n")}\\]`}</div>,
      );
      continue;
    }

    const image = /^!\[([^\]]*)]\(([^)]+)\)$/.exec(trimmed);
    if (image) {
      const rawSrc = image[2];
      const src = rawSrc.startsWith("diagrams/")
        ? `${assetBase}/${rawSrc.slice("diagrams/".length)}`
        : safeUrl(rawSrc);
      content.push(
        <figure key={key++}>
          {/* Authored figures are copied unchanged from the reviewed source. */}
          <img src={src} alt={image[1]} loading="lazy" />
          {image[1] && <figcaption>{image[1]}</figcaption>}
        </figure>,
      );
      index += 1;
      continue;
    }

    if (trimmed.startsWith("|") && nextLine.trim().startsWith("|") && isTableSeparator(nextLine)) {
      const head = splitTableRow(line);
      const rows: string[][] = [];
      index += 2;
      while (index < lines.length && lines[index].trim().startsWith("|")) {
        rows.push(splitTableRow(lines[index]));
        index += 1;
      }
      content.push(
        <div className="table-wrap" key={key++}>
          <table>
            <thead>
              <tr>
                {head.map((cell, cellIndex) => (
                  <th key={cellIndex} dangerouslySetInnerHTML={{ __html: inlineHtml(cell) }} />
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.map((row, rowIndex) => (
                <tr key={rowIndex}>
                  {row.map((cell, cellIndex) => (
                    <td key={cellIndex} dangerouslySetInnerHTML={{ __html: inlineHtml(cell) }} />
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>,
      );
      continue;
    }

    if (line.startsWith(">")) {
      const quote: string[] = [];
      while (index < lines.length && lines[index].startsWith(">")) {
        quote.push(lines[index].replace(/^>\s?/, ""));
        index += 1;
      }
      content.push(
        <blockquote
          key={key++}
          dangerouslySetInnerHTML={{ __html: quote.map((item) => inlineHtml(item)).join("<br />") }}
        />,
      );
      continue;
    }

    if (/^[-*]\s+/.test(line)) {
      const items: string[] = [];
      while (index < lines.length && /^[-*]\s+/.test(lines[index])) {
        items.push(lines[index].replace(/^[-*]\s+/, ""));
        index += 1;
      }
      content.push(
        <ul key={key++}>
          {items.map((item, itemIndex) => (
            <li key={itemIndex} dangerouslySetInnerHTML={{ __html: inlineHtml(item) }} />
          ))}
        </ul>,
      );
      continue;
    }

    if (/^\d+\.\s+/.test(line)) {
      const items: string[] = [];
      while (index < lines.length && /^\d+\.\s+/.test(lines[index])) {
        items.push(lines[index].replace(/^\d+\.\s+/, ""));
        index += 1;
      }
      content.push(
        <ol key={key++}>
          {items.map((item, itemIndex) => (
            <li key={itemIndex} dangerouslySetInnerHTML={{ __html: inlineHtml(item) }} />
          ))}
        </ol>,
      );
      continue;
    }

    const paragraph: string[] = [line];
    index += 1;
    while (index < lines.length && !isBlockStart(lines[index], lines[index + 1] ?? "")) {
      paragraph.push(lines[index]);
      index += 1;
    }
    content.push(
      <p
        key={key++}
        dangerouslySetInnerHTML={{
          __html: inlineHtml(paragraph.join(" ").replace(/\s{2,}/g, " ")),
        }}
      />,
    );
  }

  return { content, toc };
}
