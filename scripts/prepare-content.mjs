import { cp, mkdir, readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";

const projectRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const isDevelopment = process.argv.includes("--dev");
const slidesOnly = process.argv.includes("--slides-only");
const requestedSourceArgument = process.argv.find((argument) =>
  argument.startsWith("--source="),
);
const requestedSource = requestedSourceArgument
  ? path.resolve(requestedSourceArgument.slice("--source=".length))
  : null;

const entries = [
  {
    source: "content/blog/llm-foundations/01-gpt-network-architecture",
    assetSlug: "gpt-network-architecture",
    slidePath: "slides/llm-foundations/gpt-network-architecture/index.html",
    articlePath: "/blog/llm-foundations/gpt-network-architecture",
  },
  {
    source: "content/blog/llm-foundations/02-post-training",
    assetSlug: "post-training",
    slidePath: "blog/llm-foundations/post-training/slides/index.html",
    legacySlidePaths: ["slides/llm-foundations/post-training/index.html"],
    articlePath: "/blog/llm-foundations/post-training",
  },
  {
    source: "content/blog/ml-engineering/01-foundations",
    assetSlug: "ml-foundations",
    slidePath: "slides/ml-engineering/ml-foundations/index.html",
    articlePath: "/blog/ml-engineering/ml-foundations",
  },
];

for (const entry of entries) {
  const sourceRoot = path.join(projectRoot, entry.source);
  if (requestedSource && sourceRoot !== requestedSource) continue;

  const assetTarget = path.join(projectRoot, "public/assets/articles", entry.assetSlug);
  const slideTarget = path.join(projectRoot, "public", entry.slidePath);

  await mkdir(path.dirname(slideTarget), { recursive: true });
  if (!slidesOnly) {
    await mkdir(assetTarget, { recursive: true });
    await cp(path.join(sourceRoot, "figures"), assetTarget, { recursive: true });
  }

  const slideSource = await readFile(path.join(sourceRoot, "slides.html"), "utf8");
  const assetBase = `/assets/articles/${entry.assetSlug}/`;
  const slideTheme = `
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link href="https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Manrope:wght@400;500;600;700;800&family=Noto+Sans+SC:wght@400;500;600;700;800&display=swap" rel="stylesheet" />
  <style id="xiaowei-site-theme">
    :root {
      --ink: #171815 !important;
      --muted: #676a62 !important;
      --blue: #7967ff !important;
      --blue-soft: #efedff !important;
      --panel: #f4f2eb !important;
      --line: #d5d3ca !important;
      --white: #fbfaf6 !important;
      --shadow: 12px 12px 0 #c6ff48 !important;
    }
    html, body {
      background: #dedbd1 !important;
      font-family: "Manrope", "Noto Sans SC", system-ui, sans-serif !important;
    }
    .stage { border: 1px solid var(--ink); }
    .panel, .agenda-item, .section-nav { border-radius: 0 !important; }
    .controls button {
      border: 1px solid var(--ink) !important;
      border-radius: 0 !important;
      background: var(--white) !important;
      color: var(--ink) !important;
      font-family: "DM Mono", monospace !important;
    }
    .controls button:hover { background: var(--ink) !important; color: var(--white) !important; }
    .xw-slide-brand {
      position: fixed;
      z-index: 100;
      bottom: 18px;
      left: 22px;
      color: var(--ink);
      font-family: "DM Mono", monospace;
      font-size: 10px;
      letter-spacing: .08em;
      text-decoration: none;
      text-transform: uppercase;
    }
    .xw-slide-brand:hover { color: var(--blue); }
    @media print { .xw-slide-brand { display: none; } }
  </style>`;
  const brandLink = `<a class="xw-slide-brand" href="${entry.articlePath}">XW / Back to article</a>`;
  const devReloadClient = isDevelopment
    ? '<script type="module" src="/@vite/client"></script>'
    : "";
  const publishedSlide = slideSource
    .replaceAll("../../diagrams/", assetBase)
    .replace("</head>", `${slideTheme}\n  ${devReloadClient}\n</head>`)
    .replace("<body>", `<body>\n  ${brandLink}`);
  await writeFile(slideTarget, publishedSlide);

  const cleanSlidePath = `/${entry.slidePath.replace(/\/index\.html$/, "")}`;
  for (const legacySlidePath of entry.legacySlidePaths ?? []) {
    const legacyTarget = path.join(projectRoot, "public", legacySlidePath);
    await mkdir(path.dirname(legacyTarget), { recursive: true });
    await writeFile(
      legacyTarget,
      `<!doctype html><html><head><meta charset="utf-8"><meta name="robots" content="noindex"><link rel="canonical" href="${cleanSlidePath}"><script>location.replace(${JSON.stringify(cleanSlidePath)} + location.hash)</script></head><body><a href="${cleanSlidePath}">Open Slides</a></body></html>`,
    );
  }
}
