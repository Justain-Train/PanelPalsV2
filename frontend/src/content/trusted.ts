/** Ignore script-synthesized events: only real user input may start paid runs. */
export const trusted = (e: Event): boolean => e.isTrusted !== false;
