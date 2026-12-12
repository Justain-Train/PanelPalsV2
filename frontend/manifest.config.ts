import { defineManifest } from "@crxjs/vite-plugin";

export default defineManifest({
  manifest_version: 3,
  name: "PanelPals",
  version: "0.1.0",
  description: "Listen to Webtoon chapters with voiced dialogue.",
  permissions: ["storage", "offscreen", "declarativeNetRequestWithHostAccess"],
  host_permissions: [
    "https://www.webtoons.com/*",
    "https://*.pstatic.net/*",
    "http://localhost:8000/*",
  ],
  icons: { "16": "src/icons/icon-16.png", "48": "src/icons/icon-48.png", "128": "src/icons/icon-128.png" },
  background: { service_worker: "src/background.ts", type: "module" },
  content_scripts: [
    { matches: ["https://www.webtoons.com/*/viewer*"], js: ["src/content.ts"], run_at: "document_idle" },
  ],
  action: { default_popup: "src/popup/index.html", default_title: "PanelPals" },
  web_accessible_resources: [],
});
