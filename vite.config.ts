import { execFile } from "node:child_process";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { promisify } from "node:util";
import vinext from "vinext";
import { defineConfig, type Plugin } from "vite";
import hostingConfig from "./.openai/hosting.json";
import { sites } from "./build/sites-vite-plugin";

const runFile = promisify(execFile);
const projectRoot = path.dirname(fileURLToPath(import.meta.url));

function blogContentReload(): Plugin {
  const contentRoot = path.join(projectRoot, "content/blog");
  let refreshQueue = Promise.resolve();

  function sourceType(changedPath: string) {
    const absolutePath = path.resolve(changedPath);
    if (!absolutePath.startsWith(`${contentRoot}${path.sep}`)) return null;

    const sourceName = path.basename(absolutePath);
    if (sourceName === "slides.html") return "slides";
    if (sourceName === "article.md") return "article";
    return null;
  }

  return {
    name: "blog-content-reload",
    enforce: "pre",
    transform(source, id) {
      const [filename, query = ""] = id.split("?", 2);
      if (query || path.extname(filename) !== ".md") return null;

      // The RSC plugin also analyzes the changed file without its ?raw query
      // during HMR. Present that bare Markdown file as a text module so import
      // analysis never attempts to parse Markdown as JavaScript.
      return {
        code: `export default ${JSON.stringify(source)};`,
        map: null,
      };
    },
    configureServer(server) {
      server.watcher.add(contentRoot);
      server.watcher.on("change", (changedPath) => {
        const absolutePath = path.resolve(changedPath);
        const changedSource = sourceType(absolutePath);

        if (!changedSource) return;

        refreshQueue = refreshQueue
          .then(async () => {
            if (changedSource === "slides") {
              await runFile(
                process.execPath,
                [
                  path.join(projectRoot, "scripts/prepare-content.mjs"),
                  "--dev",
                  "--slides-only",
                  `--source=${path.dirname(absolutePath)}`,
                ],
                { cwd: projectRoot },
              );
            }
            server.ws.send({ type: "full-reload", path: "*" });
            const label = changedSource === "slides" ? "Slides" : "Article";
            server.config.logger.info(`${label} updated — refreshing the browser.`);
          })
          .catch((error) => {
            server.config.logger.error(`Unable to refresh blog content: ${String(error)}`);
          });
      });
    },
    handleHotUpdate(context) {
      // Markdown is imported with ?raw. Suppress Vite's default import-analysis
      // pass for the changed .md file; the full reload above re-renders the RSC
      // route with the newly invalidated raw module.
      if (sourceType(context.file) === "article") return [];
    },
  };
}

const SITE_CREATOR_PLACEHOLDER_DATABASE_ID =
  "00000000-0000-4000-8000-000000000000";

const { d1, r2 } = hostingConfig;

// macOS Seatbelt blocks FSEvents, so Codex previews need polling for HMR.
const isCodexSeatbeltSandbox = process.env.CODEX_SANDBOX === "seatbelt";

const localBindingConfig = {
  main: "./worker/index.ts",
  compatibility_flags: ["nodejs_compat"],
  d1_databases: d1
    ? [
        {
          binding: d1,
          database_name: "site-creator-d1",
          database_id: SITE_CREATOR_PLACEHOLDER_DATABASE_ID,
        },
      ]
    : [],
  r2_buckets: r2
    ? [
        {
          binding: r2,
          bucket_name: "site-creator-r2",
        },
      ]
    : [],
};

export default defineConfig(async () => {
  // Keep Wrangler and Miniflare state project-local. These are non-secret tool
  // settings; application environment belongs in ignored `.env*` files.
  process.env.WRANGLER_WRITE_LOGS ??= "false";
  process.env.WRANGLER_LOG_PATH ??= ".wrangler/logs";
  process.env.MINIFLARE_REGISTRY_PATH ??= ".wrangler/registry";

  // Wrangler snapshots its log path while the Cloudflare plugin is imported.
  const { cloudflare } = await import("@cloudflare/vite-plugin");

  return {
    assetsInclude: ["**/*.md"],
    server: isCodexSeatbeltSandbox
      ? { watch: { useFsEvents: false, usePolling: true } }
      : undefined,
    plugins: [
      blogContentReload(),
      vinext(),
      sites(),
      cloudflare({
        viteEnvironment: { name: "rsc", childEnvironments: ["ssr"] },
        config: localBindingConfig,
      }),
    ],
  };
});
