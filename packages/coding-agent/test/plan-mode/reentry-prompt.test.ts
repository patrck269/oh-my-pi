import { describe, expect, it } from "bun:test";
import { prompt } from "@oh-my-pi/pi-utils";
import planModeActivePrompt from "../../src/prompts/system/plan-mode-active.md" with { type: "text" };

const BASE = {
	planFilePath: "local://old-feature-plan.md",
	askToolName: "ask",
	writeToolName: "write",
	editToolName: "edit",
	isHashlineEditMode: false,
	askAvailable: true,
	taskAvailable: true,
	scoutAvailable: true,
	reentry: false,
	planExists: true,
} as const;

type Overrides = Partial<Record<keyof typeof BASE, boolean | string>>;

function render(overrides: Overrides = {}): string {
	return prompt.render(planModeActivePrompt, { ...BASE, ...overrides });
}

describe("plan-mode re-entry prompt", () => {
	it("only emits the Re-entry section when re-entering", () => {
		expect(render({ reentry: false })).not.toContain("## Re-entry");
		expect(render({ reentry: true })).toContain("## Re-entry");
	});
});

describe("plan-mode-active tool availability", () => {
	it("omits ask-tool directives when ask is unavailable", () => {
		const withoutAsk = render({ askAvailable: false });
		expect(withoutAsk).not.toContain("`ask` once exploration surfaces them: 2–4 mutually exclusive options");
		expect(withoutAsk).not.toContain("`ask` only for preferences/tradeoffs");
		expect(withoutAsk).not.toContain("another `ask` round");

		const withAsk = render({ askAvailable: true });
		expect(withAsk).toContain("`ask` once exploration surfaces them: 2–4 mutually exclusive options");
		expect(withAsk).toContain("`ask` only for preferences/tradeoffs");
	});

	it("records preferences as assumptions when ask is unavailable", () => {
		const withoutAsk = render({ askAvailable: false });
		expect(withoutAsk).toContain("Record as Assumptions with a recommended default");
		expect(withoutAsk).toContain("record preferences/tradeoffs as Assumptions");
		expect(withoutAsk).toContain("record remaining preference questions as Assumptions with a recommended default");
		// A prose question cannot end the turn in plan mode — no prose-terminal option.
		expect(withoutAsk).not.toContain("Presenting a choice between approaches");
	});

	it("omits scout-via-task dispatch when the task tool is unavailable", () => {
		const withoutTask = render({ taskAvailable: false, scoutAvailable: true });
		expect(withoutTask).not.toContain("(via `task`)");

		const withTask = render({ taskAvailable: true, scoutAvailable: true });
		expect(withTask).toContain("(via `task`)");
	});
});
