const svg = { viewBox: "0 0 24 24", "aria-hidden": true, focusable: "false" } as const;

export const PlayIcon = () => <svg {...svg}><path d="M8 5v14l11-7z" /></svg>;
export const PauseIcon = () => <svg {...svg}><path d="M7 5h4v14H7zM13 5h4v14h-4z" /></svg>;
export const Back10Icon = () => (
  <svg {...svg}><path d="M12 5V2L7 6l5 4V7a6 6 0 1 1-6 6H4a8 8 0 1 0 8-8z" /></svg>
);
export const Fwd10Icon = () => (
  <svg {...svg}><path d="M12 5V2l5 4-5 4V7a6 6 0 1 0 6 6h2a8 8 0 1 1-8-8z" /></svg>
);
export const MinimizeIcon = () => <svg {...svg}><path d="M5 17h14v2H5z" /></svg>;
export const ExpandIcon = () => <svg {...svg}><path d="M5 5h6v2H7v4H5zm8 0h6v6h-2V7h-4zM5 13h2v4h4v2H5zm12 0h2v6h-6v-2h4z" /></svg>;
