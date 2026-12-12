export const REFERER_RULE_ID = 1;

export async function registerRefererRule(): Promise<void> {
  await chrome.declarativeNetRequest.updateSessionRules({
    removeRuleIds: [REFERER_RULE_ID],
    addRules: [
      {
        id: REFERER_RULE_ID,
        priority: 1,
        action: {
          type: "modifyHeaders",
          requestHeaders: [{ header: "Referer", operation: "set", value: "https://www.webtoons.com/" }],
        },
        condition: {
          requestDomains: ["pstatic.net"],
          initiatorDomains: [chrome.runtime.id],
          resourceTypes: ["xmlhttprequest", "image", "other"],
        },
      },
    ],
  });
}

export function initRefererRule(): void {
  const run = () => registerRefererRule().catch((e) => console.error("PanelPals referer rule failed", e));
  chrome.runtime.onInstalled.addListener(run);
  chrome.runtime.onStartup.addListener(run);
}
