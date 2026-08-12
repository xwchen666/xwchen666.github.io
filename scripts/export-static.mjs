import { cp, mkdir, readFile, writeFile } from "node:fs/promises";
import { spawn } from "node:child_process";
import path from "node:path";
import { fileURLToPath } from "node:url";

const projectRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const exportRoot = path.join(projectRoot, "pages-dist");
const port = 4310;
const origin = `http://127.0.0.1:${port}`;

const routes = [
  "/",
  "/blog",
  "/blog/llm-foundations/gpt-network-architecture",
  "/blog/llm-foundations/post-training",
  "/blog/ml-engineering/ml-foundations",
  "/projects",
  "/cv",
];

function staticHtml(html) {
  const mathJax = `<script>window.MathJax={tex:{inlineMath:[['$','$'],['\\\\(','\\\\)']],displayMath:[['$$','$$'],['\\\\[','\\\\]']],processEscapes:true},options:{skipHtmlTags:['script','noscript','style','textarea','pre','code']}};</script><script defer src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-chtml.js"></script>`;
  return html
    .replace(/<link rel="modulepreload"[^>]*>/g, "")
    .replace(/<script id="_R_">[\s\S]*?<\/script>/g, "")
    .replace(/<script>self\.__VINEXT_[\s\S]*?<\/script>/g, "")
    .replace(/<script>import\([\s\S]*?<\/script>/g, "")
    .replace("</body>", `${mathJax}</body>`);
}

async function waitForServer() {
  for (let attempt = 0; attempt < 80; attempt += 1) {
    try {
      const response = await fetch(origin);
      if (response.ok) return;
    } catch {
      // The production server is still starting.
    }
    await new Promise((resolve) => setTimeout(resolve, 250));
  }
  throw new Error("Timed out waiting for the production server.");
}

await mkdir(exportRoot, { recursive: true });
await cp(path.join(projectRoot, "dist/client"), exportRoot, { recursive: true });

const server = spawn(
  process.execPath,
  ["node_modules/vinext/dist/cli.js", "start", "--port", String(port), "--hostname", "127.0.0.1"],
  { cwd: projectRoot, stdio: ["ignore", "pipe", "pipe"] },
);

let serverLog = "";
server.stdout.on("data", (chunk) => {
  serverLog += chunk.toString();
});
server.stderr.on("data", (chunk) => {
  serverLog += chunk.toString();
});

try {
  await waitForServer();
  for (const route of routes) {
    const response = await fetch(`${origin}${route}`);
    if (!response.ok) throw new Error(`Could not export ${route}: ${response.status}`);
    const html = staticHtml(await response.text());
    const routeDir = route === "/" ? exportRoot : path.join(exportRoot, route.slice(1));
    await mkdir(routeDir, { recursive: true });
    await writeFile(path.join(routeDir, "index.html"), html);
  }
  await writeFile(path.join(exportRoot, ".nojekyll"), "");
  const home = await readFile(path.join(exportRoot, "index.html"), "utf8");
  await writeFile(path.join(exportRoot, "404.html"), home);
} catch (error) {
  throw new Error(`${error.message}\n${serverLog}`);
} finally {
  server.kill("SIGTERM");
}
