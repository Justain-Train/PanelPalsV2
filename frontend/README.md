# PanelPals extension

Chrome MV3 extension (Preact + Vite + TypeScript) that streams narrated Webtoon chapters from the PanelPals backend.

## Setup
    cd frontend
    npm install

## Build and load
    npm run build

Open `chrome://extensions`, enable Developer mode, choose "Load unpacked", and select `frontend/dist`.

## Dev / checks
    npm run dev        # vite dev with HMR
    npm run typecheck
    npm test

## Manual test (player + popup)
1. `npm run build`, load `frontend/dist` unpacked, start the backend on `http://localhost:8000`.
2. Open a Webtoon episode viewer page. A floating PanelPals player appears bottom-right; on other pages it does not.
3. Popup (toolbar icon): on a non-episode tab it says "Open a Webtoon episode"; on an episode it shows the title and episode. Expand "Connection" to set Backend URL / API key (key is never shown back; blank keeps the saved one).
4. Press Play in the popup or page player: "Processing chapter…", then audio starts; panel number, progress, -10/+10 and speed (0.75x-2x) work from both UIs and stay in sync.
5. Minimize the page player, reload: it stays minimized. Stop the backend and press Play: an error with Retry appears.
6. Check keyboard Tab focus rings and dark mode (OS setting).
