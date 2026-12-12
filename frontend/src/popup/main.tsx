import { render } from "preact";
import "../ui/tokens.css";
import "../ui/components.css";
import { App } from "./App";

render(<App />, document.getElementById("app")!);
