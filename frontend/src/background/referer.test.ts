import { describe, expect, it } from "vitest";
import { installChromeStub } from "../test/chromeStub";
import { registerRefererRule, REFERER_RULE_ID } from "./referer";

describe("registerRefererRule", () => {
  it("is idempotent (removes then adds the same id)", async () => {
    const c = installChromeStub();
    await registerRefererRule();
    await registerRefererRule();
    const arg = c.declarativeNetRequest.updateSessionRules.mock.calls[1]![0];
    expect(arg.removeRuleIds).toEqual([REFERER_RULE_ID]);
    expect(arg.addRules[0].condition.initiatorDomains).toEqual(["test-extension-id"]);
  });
});
