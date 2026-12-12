import { initRefererRule } from "./background/referer";
import { createOrchestrator } from "./background/orchestrator";

initRefererRule();
createOrchestrator().init();
