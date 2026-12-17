import { beforeAll, describe, expect, it, vi } from "bun:test";
import { type } from "@oh-my-pi/omptype";
import type { AgentTool } from "@oh-my-pi/pi-agent-core";
import * as compactionModule from "@oh-my-pi/pi-agent-core/compaction";
import type { AssistantMessage, Context } from "@oh-my-pi/pi-ai";
import { createMockModel } from "@oh-my-pi/pi-ai/providers/mock";
import { AssistantMessageEventStream } from "@oh-my-pi/pi-ai/utils/event-stream";
import { type CustomMessage, convertToLlm } from "@oh-my-pi/pi-coding-agent/session/messages";
import {
	assistantMessage,
	compactionResult,
	sonnet,
	toolCallResponse,
	useSessionHarness,
} from "./helpers/agent-session-8";

describe("AgentSession tool-call loop guard", () => {
	const harness = useSessionHarness();
	beforeAll(() => harness.authStorage.keys.setRuntime("openai", "openai-test-key"));

	function mockTool(name: string, output: string): AgentTool {
		return {
			name,
			label: name,
			description: `Mock ${name}`,
			parameters: type({ "command?": "string", "path?": "string", "sessions?": "string[]", "timeout?": "number" }),
			execute: async () => ({ content: [{ type: "text", text: output }] }),
		};
	}

	/** Runs one prompt whose model makes `calls` in turn, then answers; returns the mock and the loop redirects. */
	async function run(tool: AgentTool, calls: [string, Record<string, unknown>][], exemptTools?: string[]) {
		const mock = createMockModel({
			provider: "openai",
			responses: [
				...calls.map(([name, args], i) => toolCallResponse(name, args, `tc-${i}`)),
				{ content: ["Done."] },
			],
		});
		const { session, settings } = harness.create({
			mock,
			model: mock,
			tools: [tool],
			agent: { convertToLlm },
			settings: {
				"todo.enabled": false,
				"model.toolCallLoopGuard.enabled": true,
				"model.toolCallLoopGuard.threshold": 2,
				...(exemptTools && { "model.toolCallLoopGuard.exemptTools": exemptTools }),
			},
		});
		settings.setModelRole("default", `${mock.provider}/${mock.id}`);
		await session.prompt("go");
		await session.waitForIdle();
		const redirects = session.agent.state.messages.filter(
			(message): message is CustomMessage =>
				message.role === "custom" && message.customType === "tool-call-loop-redirect",
		);
		return { mock, session, redirects };
	}

	it("injects a hidden redirect before the next model call", async () => {
		const bash = mockTool("bash", "1263 passed, 4 skipped");
		const call: [string, Record<string, unknown>] = ["bash", { command: "pytest -q" }];
		const { mock, redirects } = await run(bash, [call, call], ["wait"]);

		expect(mock.calls).toHaveLength(3);
		const lastContext = JSON.stringify(mock.calls[2]!.context.messages);
		expect(lastContext).toContain("tool_call_loop_detected");
		expect(lastContext).toContain("1263 passed, 4 skipped");
		expect(redirects).toHaveLength(1);
		expect(redirects[0]!.display).toBe(false);
	});

	it.each([
		{
			scenario: "exempt tool command",
			command: "mcp__peers_wait --json {}",
			exempt: "mcp__peers_wait",
			redirects: 0,
		},
		{ scenario: "other tool command", command: "mcp__other_tool --json {}", exempt: "mcp__peers_wait", redirects: 1 },
		{ scenario: "reserved shell command", command: "grep -r toolCommands", exempt: "grep", redirects: 1 },
		{ scenario: "transport exemption", command: "git status", exempt: "bash", redirects: 0 },
	])("applies loop exemptions to $scenario", async ({ command, exempt, redirects }) => {
		const call: [string, Record<string, unknown>] = ["bash", { command }];
		const result = await run(mockTool("bash", "No new results"), [call, call], [exempt]);

		expect(result.mock.calls).toHaveLength(3);
		expect(result.session.agent.state.messages.filter(message => message.role === "toolResult")).toHaveLength(2);
		expect(result.redirects).toHaveLength(redirects);
	});

	it.each([
		{ scenario: "still-running poll", result: "Still running", noop: false, redirects: 0 },
		// The corrective re-arms the guard (compactOnRepeat), so the third poll starts a new streak.
		{
			scenario: "empty poll with no turn in flight",
			result: "No turns in flight to wait for.",
			noop: true,
			redirects: 1,
		},
	])(
		"exempts repeated vibe_wait calls by default unless the poll is noop (issue #15011): $scenario",
		async ({ result, noop, redirects }) => {
			const call: [string, Record<string, unknown>] = ["vibe_wait", { sessions: ["worker"], timeout: 600 }];
			const tool: AgentTool = {
				...mockTool("vibe_wait", result),
				execute: async () => ({ content: [{ type: "text", text: result }], useless: true, noop }),
			};
			const outcome = await run(tool, [call, call, call]);

			expect(outcome.mock.calls).toHaveLength(4);
			expect(outcome.redirects).toHaveLength(redirects);
		},
	);

	it("redirects a streak of varied calls to tools that do not exist (issue #10876)", async () => {
		const { mock, redirects } = await run(
			mockTool("write", "written"),
			[
				["wri", { path: "a.txt" }],
				["ed", { path: "b.txt" }],
			],
			[],
		);

		expect(mock.calls).toHaveLength(3);
		expect(redirects).toHaveLength(1);
		expect(redirects[0]!.details).toMatchObject({ kind: "unresolved_tool_call", toolName: "ed", count: 2 });
		expect(JSON.stringify(redirects[0]!.content)).toContain("tools that do not exist");
	});

	it("redirects a multi-turn cycle and names its steps", async () => {
		const make = toolCallResponse("bash", { command: "make" }, "tc-make");
		const status = toolCallResponse("bash", { command: "git status" }, "tc-status");
		const mock = createMockModel({
			provider: "openai",
			responses: [make, status, make, status, { content: ["Changed approach."] }],
		});
		const { session, settings } = harness.create({
			mock,
			model: mock,
			tools: [mockTool("bash", "same output")],
			agent: { convertToLlm },
			settings: {
				"todo.enabled": false,
				"model.toolCallLoopGuard.enabled": true,
				"model.toolCallLoopGuard.threshold": 5,
				"model.toolCallLoopGuard.maxCyclePeriod": 8,
				"model.toolCallLoopGuard.cycleRepeats": 2,
				"model.toolCallLoopGuard.exemptTools": [],
			},
		});
		settings.setModelRole("default", `${mock.provider}/${mock.id}`);

		await session.prompt("build it");
		await session.waitForIdle();

		expect(mock.calls).toHaveLength(5);
		const redirects = session.agent.state.messages.filter(
			(message): message is CustomMessage =>
				message.role === "custom" && message.customType === "tool-call-loop-redirect",
		);
		expect(redirects).toHaveLength(1);
		expect(redirects[0]!.details).toMatchObject({ kind: "tool_call_cycle", period: 2, count: 2 });
		const content = JSON.stringify(redirects[0]!.content);
		expect(content).toContain("You are cycling");
		expect(content).toContain('bash {\\"command\\":\\"make\\"}');
		expect(content).toContain('bash {\\"command\\":\\"git status\\"}');
	});

	describe("after an ignored corrective", () => {
		/** Session whose model repeats one identical call for four turns, then answers. */
		function createLoopingSession(compactOnRepeat: boolean) {
			const model = sonnet();
			const contexts: Context[] = [];
			let callCount = 0;
			const { session, settings } = harness.create({
				model,
				tools: [mockTool("bash", "1263 passed, 4 skipped")],
				agent: {
					convertToLlm,
					streamFn: (_model, context) => {
						contexts.push(context);
						const index = callCount++;
						const toolCallTurn = index < 4;
						const message: AssistantMessage = assistantMessage(
							toolCallTurn
								? [{ type: "toolCall", id: `tc-${index}`, name: "bash", arguments: { command: "pytest -q" } }]
								: "Stopped repeating.",
							{ stopReason: toolCallTurn ? "toolUse" : "stop" },
						);
						const stream = new AssistantMessageEventStream();
						queueMicrotask(() => {
							stream.push({ type: "start", partial: message });
							stream.push({ type: "done", reason: toolCallTurn ? "toolUse" : "stop", message });
						});
						return stream;
					},
				},
				settings: {
					"compaction.enabled": true,
					"compaction.methodOrder": ["soft"],
					"compaction.midTurnEnabled": false,
					"compaction.keepRecentTokens": 1,
					"contextPromotion.enabled": false,
					"todo.enabled": false,
					"model.toolCallLoopGuard.enabled": true,
					"model.toolCallLoopGuard.threshold": 2,
					"model.toolCallLoopGuard.exemptTools": [],
					"model.toolCallLoopGuard.compactOnRepeat": compactOnRepeat,
				},
			});
			settings.setModelRole("default", `${model.provider}/${model.id}`);
			return { session, contexts };
		}

		it("compacts the context when the loop trips again", async () => {
			const compactSpy = vi
				.spyOn(compactionModule, "compact")
				.mockImplementation(async preparation => compactionResult(preparation, "LOOP-COMPACTED"));
			const { session, contexts } = createLoopingSession(true);
			await session.prompt("run checks");
			await session.waitForIdle();

			// Turn 2 trips and gets the corrective; turns 3-4 trip again, so the
			// context is compacted before the fifth call instead of redirected twice.
			expect(contexts).toHaveLength(5);
			expect(JSON.stringify(contexts[2]!.messages)).toContain("tool_call_loop_detected");
			expect(compactSpy).toHaveBeenCalledTimes(1);
			expect(JSON.stringify(contexts[4]!.messages)).toContain("LOOP-COMPACTED");
			expect(session.agent.state.messages.at(-1)).toMatchObject({ role: "assistant", stopReason: "stop" });
		});

		it("keeps redirecting without compaction when compactOnRepeat is off", async () => {
			const compactSpy = vi.spyOn(compactionModule, "compact");
			const { session, contexts } = createLoopingSession(false);
			await session.prompt("run checks");
			await session.waitForIdle();

			expect(contexts).toHaveLength(5);
			expect(compactSpy).not.toHaveBeenCalled();
			expect(
				session.agent.state.messages.filter(
					message => message.role === "custom" && message.customType === "tool-call-loop-redirect",
				),
			).toHaveLength(3);
		});
	});
});
