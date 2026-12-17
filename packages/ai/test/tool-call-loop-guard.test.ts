import { describe, expect, test } from "bun:test";
import type { ToolCall } from "@oh-my-pi/pi-ai";
import { type RepeatedToolCallDetection, ToolCallLoopGuard } from "@oh-my-pi/pi-ai/utils/tool-call-loop-guard";
import { INTENT_FIELD } from "@oh-my-pi/pi-wire";
import { assistantMessage, toolResultMessage } from "./helpers/uai2";

interface CallSpec {
	name: string;
	args?: Record<string, unknown>;
	/** Result text; omitted → no tool result recorded. */
	result?: string;
	isError?: boolean;
	useless?: boolean;
}

let nextId = 0;

/** One assistant turn issuing `calls` (optionally after `text`), with their results. */
function turn(calls: CallSpec[], text?: string) {
	const toolCalls: ToolCall[] = calls.map(({ name, args = {} }) => ({
		type: "toolCall",
		id: `tc_${nextId++}`,
		name,
		arguments: args,
	}));
	const message = assistantMessage([...(text ? [{ type: "text" as const, text }] : []), ...toolCalls], {
		api: "openai-responses",
		provider: "openai",
		model: "test-model",
	});
	const toolResults = calls.flatMap(({ name, result, isError = false, useless }, index) =>
		result === undefined
			? []
			: [
					toolResultMessage(toolCalls[index]!.id, result, {
						toolName: name,
						isError,
						...(useless === undefined ? {} : { useless }),
					}),
				],
	);
	return { message, toolResults };
}

const bash = (command: string, result?: string): CallSpec => ({ name: "bash", args: { command }, result });
const guardOf = (threshold: number, exemptTools: string[] = []) => new ToolCallLoopGuard({ threshold, exemptTools });

describe("ToolCallLoopGuard", () => {
	test("detects the fifth consecutive identical tool call", () => {
		const guard = guardOf(5, ["job", "irc"]);
		const call = { name: "bash", args: { command: "pytest -q", timeout: 120 }, result: "1263 passed, 4 skipped" };
		const detections = Array.from({ length: 5 }, () => guard.recordTurn(turn([call])));
		expect(detections.slice(0, 4)).toEqual([null, null, null, null]);
		expect(detections[4]).toEqual({
			kind: "repeated_tool_call",
			toolName: "bash",
			count: 5,
			resultSummary: "1263 passed, 4 skipped",
			argumentsSummary: '{"command":"pytest -q","timeout":120}',
		});
	});

	test("detects incrementing echo suffixes when assistant text repeats", () => {
		const guard = guardOf(5);
		const detections = Array.from({ length: 5 }, (_, i) =>
			guard.recordTurn(turn([bash(`echo merge-live-${i}`)], "Merging the next live revision.")),
		);
		expect(detections.slice(0, 4)).toEqual([null, null, null, null]);
		expect(detections[4]).toMatchObject({ toolName: "bash", count: 5 });
	});

	test.each([
		[
			"reads of distinct file paths",
			(i: number) => turn([{ name: "read", args: { path: `src/file-${i}.ts` } }], "Reading."),
		],
		[
			"grep pagination through skip",
			(i: number) => turn([{ name: "grep", args: { pattern: "todo", path: "src", skip: i * 100 } }], "Next page."),
		],
		[
			"a shell sweep over distinct test files",
			(i: number) => turn([bash(`bun test test/case-${i}.test.ts`)], "Next file."),
		],
		[
			"value drift when assistant text changes",
			(i: number) => turn([bash(`echo merge-live-${i}`)], `Iteration ${i}.`),
		],
	])("does not flag %s", (_, makeTurn) => {
		const guard = guardOf(5);
		for (let i = 0; i < 8; i++) expect(guard.recordTurn(makeTurn(i))).toBeNull();
	});

	test("resets value-drift counts after a turn without tool calls", () => {
		const guard = guardOf(3);
		const text = "Continue checking the merge status.";
		const drift = (i: number) => turn([bash(`echo merge-live-${i}`)], text);
		expect([drift(1), turn([], text), drift(2), drift(3)].map(t => guard.recordTurn(t))).toEqual([
			null,
			null,
			null,
			null,
		]);
		expect(guard.recordTurn(drift(4))).toMatchObject({ toolName: "bash", count: 3 });
	});

	test("canonicalizes argument key order and ignores harness intent fields", () => {
		const guard = guardOf(2);
		expect(guard.recordTurn(turn([{ name: "read", args: { path: "a.ts", [INTENT_FIELD]: "first" } }]))).toBeNull();
		expect(
			guard.recordTurn(turn([{ name: "read", args: { [INTENT_FIELD]: "second", path: "a.ts" } }])),
		).toMatchObject({
			toolName: "read",
			count: 2,
		});
	});

	test("resets the consecutive count on a different call", () => {
		const guard = guardOf(3);
		const turns = [
			turn([bash("pytest -q")]),
			turn([{ name: "read", args: { path: "src/index.ts" } }]),
			turn([bash("pytest -q")]),
		];
		expect(turns.map(t => guard.recordTurn(t))).toEqual([null, null, null]);
	});

	test("re-detects continued identical calls past the threshold (issue #12564)", () => {
		const guard = guardOf(2);
		const counts = Array.from({ length: 4 }, () => guard.recordTurn(turn([{ name: "todo" }]))?.count ?? null);
		expect(counts).toEqual([null, 2, 3, 4]);
	});

	test("ignores exempt polling tools", () => {
		const guard = guardOf(2, ["job"]);
		const poll = () => turn([{ name: "job", args: { poll: ["abc"] }, result: "running" }]);
		expect([poll(), poll()].map(t => guard.recordTurn(t))).toEqual([null, null]);
	});
});

describe("ToolCallLoopGuard multi-call turns", () => {
	const batchA = () => [bash("echo a"), { name: "read", args: { path: "a.ts" } }];

	test("counts consecutive identical multi-call batches toward the threshold", () => {
		const guard = guardOf(3);
		expect([batchA(), batchA()].map(calls => guard.recordTurn(turn(calls)))).toEqual([null, null]);
		expect(guard.recordTurn(turn(batchA()))).toMatchObject({ toolName: "bash", count: 3 });
	});

	test("resets on a turn with no tool calls", () => {
		const guard = guardOf(2);
		expect([turn(batchA()), turn([]), turn(batchA())].map(t => guard.recordTurn(t))).toEqual([null, null, null]);
	});

	// An exempt poll between identical turns hides the loop only when it was idle: its tool
	// flagged the result useless, nothing was injected, and it did not fail.
	test.each([
		{
			label: "an idle wait",
			between: () => turn([{ name: "wait", result: "Wait limit reached.", useless: true }]),
			idle: true,
		},
		{
			label: "a wait that returned something, even repeated text",
			between: () => turn([{ name: "wait", result: "A service finished.", useless: false }]),
			idle: false,
		},
		{
			label: "an idle wait with injected context",
			between: () => ({
				...turn([{ name: "wait", result: "Wait limit reached.", useless: true }]),
				injectedContext: true,
			}),
			idle: false,
		},
		{
			label: "a failed exempt call",
			between: () => turn([{ name: "grep", args: { pattern: "x" }, result: "Invalid regex.", isError: true }]),
			idle: false,
		},
		{
			label: "an idle aliased poll",
			between: () => turn([{ name: "dispatch", result: "Poll completed", useless: true }]),
			idle: true,
			alias: true,
		},
		{
			label: "a non-idle aliased poll",
			between: () => turn([{ name: "dispatch", result: "Poll completed", useless: false }]),
			idle: false,
			alias: true,
		},
	])("$label between identical turns: keeps counting = $idle", ({ between, idle, alias }) => {
		const guard = new ToolCallLoopGuard({
			threshold: 2,
			exemptTools: alias ? ["poll"] : ["wait", "grep"],
			exemptionAlias: alias ? call => (call.name === "dispatch" ? "poll" : undefined) : undefined,
		});
		const pytest = () => turn([bash("pytest")]);
		const counts = [pytest(), between(), pytest(), between(), pytest()].map(t => guard.recordTurn(t)?.count ?? null);
		expect(counts).toEqual(idle ? [null, null, 2, null, 3] : [null, null, null, null, null]);
	});

	test("counts a mixed batch and reports the first non-exempt call", () => {
		const guard = guardOf(2, ["read"]);
		const mixed = (results: boolean) => [
			{ name: "read", args: { path: "a.ts" }, result: results ? "file contents" : undefined },
			bash("echo a", results ? "command output" : undefined),
		];
		expect(guard.recordTurn(turn(mixed(false)))).toBeNull();
		expect(guard.recordTurn(turn(mixed(true)))).toEqual({
			kind: "repeated_tool_call",
			toolName: "bash",
			count: 2,
			resultSummary: "command output",
			argumentsSummary: '{"command":"echo a"}',
		});
	});

	test("reports the non-exempt call in a batch containing an exempt alias", () => {
		const guard = new ToolCallLoopGuard({
			threshold: 2,
			exemptTools: ["poll"],
			exemptionAlias: call => call.arguments.target as string,
		});
		const calls = [
			{ name: "dispatch", args: { target: "poll" } },
			{ name: "dispatch", args: { target: "edit" } },
		];
		expect(guard.recordTurn(turn(calls))).toBeNull();
		expect(guard.recordTurn(turn(calls))).toMatchObject({
			toolName: "dispatch",
			count: 2,
			argumentsSummary: '{"target":"edit"}',
		});
	});

	test("treats reordered parallel calls as the same batch", () => {
		const guard = guardOf(2);
		expect(guard.recordTurn(turn(batchA()))).toBeNull();
		expect(guard.recordTurn(turn(batchA().reverse()))).toMatchObject({ count: 2 });
	});

	test("does not count alternating distinct batches", () => {
		const guard = guardOf(2);
		const turns = [batchA(), [bash("echo b")], batchA(), [bash("echo b")]];
		expect(turns.map(calls => guard.recordTurn(turn(calls)))).toEqual([null, null, null, null]);
	});
});

describe("ToolCallLoopGuard unresolved tool calls (issue #10876)", () => {
	/** Calls naming no tool, each answered `Tool <name> not found`. */
	function missTurn(name: string, args: Record<string, unknown> = {}) {
		const t = turn([{ name, args, result: `Tool ${name} not found`, isError: true }]);
		return { ...t, unresolvedToolCallIds: t.toolResults.map(r => r.toolCallId) };
	}
	const hitTurn = (name: string, args: Record<string, unknown> = {}) => turn([{ name, args, result: "ok" }]);

	test("trips on a streak of unresolved calls that vary in name and arguments", () => {
		const guard = guardOf(3);
		expect(guard.recordTurn(missTurn("wri", { path: "a.txt" }))).toBeNull();
		expect(guard.recordTurn(missTurn("wri", { path: "b.txt" }))).toBeNull();
		expect(guard.recordTurn(missTurn("ed", { path: "c.txt" }))).toEqual({
			kind: "unresolved_tool_call",
			toolName: "ed",
			count: 3,
			resultSummary: "Tool ed not found",
			argumentsSummary: '{"path":"c.txt"}',
		});
		// Still stuck: keeps reporting past the threshold, like the identical-call bound.
		expect(guard.recordTurn(missTurn("ba"))).toMatchObject({ kind: "unresolved_tool_call", count: 4 });
	});

	test("reports identical unresolved calls as unresolved, not as an argument repeat", () => {
		const guard = guardOf(2);
		expect(guard.recordTurn(missTurn("wri"))).toBeNull();
		expect(guard.recordTurn(missTurn("wri"))).toMatchObject({
			kind: "unresolved_tool_call",
			toolName: "wri",
			count: 2,
		});
	});

	test("a resolved call breaks the streak, so a typo then a recovery never trips", () => {
		const guard = guardOf(2);
		const turns = [missTurn("wri"), hitTurn("write"), missTurn("ed"), hitTurn("edit")];
		expect(turns.map(t => guard.recordTurn(t))).toEqual([null, null, null, null]);
	});

	test("a turn mixing an unresolved call with a resolved one breaks the streak", () => {
		const guard = guardOf(2);
		const mixed = turn([
			{ name: "read", args: { path: "a.ts" }, result: "ok" },
			{ name: "ed", result: "Tool ed not found", isError: true },
		]);
		const turns = [
			missTurn("wri"),
			{ ...mixed, unresolvedToolCallIds: [mixed.toolResults[1]!.toolCallId] },
			missTurn("ba"),
		];
		expect(turns.map(t => guard.recordTurn(t))).toEqual([null, null, null]);
	});
});

describe("ToolCallLoopGuard multi-turn cycles", () => {
	/** A turn calling one tool, answered with `result`. */
	const step = (name: string, args: Record<string, unknown>, result = `${name} output`) =>
		turn([{ name, args, result }]);

	/** Eight distinct turns, as in the observed 8-turn agent loop. */
	const periodEight = () => [
		step("read", { path: "src/a.ts" }),
		step("grep", { pattern: "foo", path: "src" }),
		step("bash", { command: "bun test" }),
		step("read", { path: "src/b.ts" }),
		step("edit", { path: "src/a.ts", input: "x" }),
		step("bash", { command: "git diff" }),
		step("lsp", { action: "diagnostics", file: "src/a.ts" }),
		step("read", { path: "src/c.ts" }),
	];

	const guardOptions = { threshold: 5, exemptTools: ["wait"], maxCyclePeriod: 8, cycleRepeats: 3 };

	test("trips when an 8-turn sequence repeats three times back to back", () => {
		const guard = new ToolCallLoopGuard(guardOptions);
		const results: Array<RepeatedToolCallDetection | null> = [];
		for (let repeat = 0; repeat < 3; repeat++) {
			for (const t of periodEight()) results.push(guard.recordTurn(t));
		}
		expect(results.slice(0, -1).every(result => result === null)).toBe(true);
		expect(results.at(-1)).toEqual({
			kind: "tool_call_cycle",
			toolName: "read",
			count: 3,
			resultSummary: "read output",
			argumentsSummary: '{"path":"src/c.ts"}',
			period: 8,
			cycle: [
				'read {"path":"src/a.ts"}',
				'grep {"path":"src","pattern":"foo"}',
				'bash {"command":"bun test"}',
				'read {"path":"src/b.ts"}',
				'edit {"input":"x","path":"src/a.ts"}',
				'bash {"command":"git diff"}',
				'lsp {"action":"diagnostics","file":"src/a.ts"}',
				'read {"path":"src/c.ts"}',
			],
		});
	});

	test("trips on a 3-turn cycle and needs a full new set of repeats to trip again", () => {
		const guard = new ToolCallLoopGuard(guardOptions);
		const cycle = () => [
			step("read", { path: "a.ts" }),
			step("bash", { command: "make" }),
			step("grep", { pattern: "err" }),
		];
		const results: Array<RepeatedToolCallDetection | null> = [];
		for (let repeat = 0; repeat < 5; repeat++) {
			for (const t of cycle()) results.push(guard.recordTurn(t));
		}
		const trips = results.flatMap((result, index) => (result ? [index] : []));
		// Turn 9 completes the third repetition; the next trip needs three more full cycles.
		expect(trips).toEqual([8]);
		expect(results[8]).toMatchObject({ kind: "tool_call_cycle", period: 3, count: 3, toolName: "grep" });
		for (const t of cycle()) results.push(guard.recordTurn(t));
		expect(results.at(-1)).toMatchObject({ kind: "tool_call_cycle", period: 3 });
	});

	test("does not trip when one turn of the cycle differs", () => {
		const guard = new ToolCallLoopGuard(guardOptions);
		for (let repeat = 0; repeat < 3; repeat++) {
			const turns = periodEight();
			// The second repetition reads a different file once: the sequence is not a strict repeat.
			if (repeat === 1) turns[3] = step("read", { path: "src/d.ts" });
			for (const t of turns) expect(guard.recordTurn(t)).toBeNull();
		}
	});

	test("leaves identical consecutive turns to the threshold rule", () => {
		const guard = new ToolCallLoopGuard({ ...guardOptions, threshold: 10 });
		for (let index = 0; index < 9; index++) {
			expect(guard.recordTurn(step("bash", { command: "pytest" }))).toBeNull();
		}
		expect(guard.recordTurn(step("bash", { command: "pytest" }))).toMatchObject({
			kind: "repeated_tool_call",
			count: 10,
		});
	});

	test("skips idle exempt polls inside a cycle and resets on productive ones", () => {
		const idleWait = () => turn([{ name: "wait", result: "Wait limit reached.", useless: true }]);
		const cycle = () => [step("read", { path: "a.ts" }), step("bash", { command: "make" })];

		const skipping = new ToolCallLoopGuard(guardOptions);
		const results: Array<RepeatedToolCallDetection | null> = [];
		for (let repeat = 0; repeat < 3; repeat++) {
			for (const t of cycle()) {
				results.push(skipping.recordTurn(t));
				results.push(skipping.recordTurn(idleWait()));
			}
		}
		expect(results.filter(result => result !== null)).toHaveLength(1);
		expect(results.at(-2)).toMatchObject({ kind: "tool_call_cycle", period: 2 });

		const resetting = new ToolCallLoopGuard(guardOptions);
		for (let repeat = 0; repeat < 3; repeat++) {
			for (const t of cycle()) {
				expect(resetting.recordTurn(t)).toBeNull();
				expect(resetting.recordTurn(step("wait", {}, "A job finished."))).toBeNull();
			}
		}
	});

	test("resets the cycle history after a turn without tool calls", () => {
		const guard = new ToolCallLoopGuard(guardOptions);
		const cycle = () => [step("read", { path: "a.ts" }), step("bash", { command: "make" })];
		for (let repeat = 0; repeat < 3; repeat++) {
			if (repeat === 2) expect(guard.recordTurn(turn([], "Thinking."))).toBeNull();
			for (const t of cycle()) expect(guard.recordTurn(t)).toBeNull();
		}
	});

	test("keeps only the newest period * repeats turns", () => {
		const guard = new ToolCallLoopGuard({ ...guardOptions, maxCyclePeriod: 4, cycleRepeats: 2 });
		const cycle = () => [
			step("read", { path: "a.ts" }),
			step("grep", { pattern: "x" }),
			step("bash", { command: "make" }),
			step("lsp", { action: "hover" }),
			step("read", { path: "b.ts" }),
		];
		// A 5-turn cycle needs 10 turns of history; the bound keeps 8, so it never trips.
		for (let repeat = 0; repeat < 4; repeat++) {
			for (const t of cycle()) expect(guard.recordTurn(t)).toBeNull();
		}
	});

	test("is off without a cycle period", () => {
		const guard = new ToolCallLoopGuard({ threshold: 5, exemptTools: [] });
		for (let repeat = 0; repeat < 4; repeat++) {
			for (const t of periodEight()) expect(guard.recordTurn(t)).toBeNull();
		}
	});

	test("reset forgets a partial cycle", () => {
		const guard = new ToolCallLoopGuard(guardOptions);
		const cycle = () => [step("read", { path: "a.ts" }), step("bash", { command: "make" })];
		for (let repeat = 0; repeat < 2; repeat++) {
			for (const t of cycle()) guard.recordTurn(t);
		}
		guard.reset();
		for (const t of cycle()) expect(guard.recordTurn(t)).toBeNull();
	});
});
