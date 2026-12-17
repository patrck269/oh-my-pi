import { afterEach, beforeEach, describe, expect, it, spyOn } from "bun:test";
import * as path from "node:path";
import { type } from "@oh-my-pi/omptype";
import { Agent, type AgentTool } from "@oh-my-pi/pi-agent-core";
import * as compactionModule from "@oh-my-pi/pi-agent-core/compaction";
import type { AssistantMessage, Context } from "@oh-my-pi/pi-ai";
import { createMockModel } from "@oh-my-pi/pi-ai/providers/mock";
import { AssistantMessageEventStream } from "@oh-my-pi/pi-ai/utils/event-stream";
import { getBundledModel } from "@oh-my-pi/pi-catalog/models";
import { ModelRegistry } from "@oh-my-pi/pi-coding-agent/config/model-registry";
import { Settings } from "@oh-my-pi/pi-coding-agent/config/settings";
import { AgentSession } from "@oh-my-pi/pi-coding-agent/session/agent-session";
import { AuthStorage } from "@oh-my-pi/pi-coding-agent/session/auth-storage";
import { type CustomMessage, convertToLlm } from "@oh-my-pi/pi-coding-agent/session/messages";
import { SessionManager } from "@oh-my-pi/pi-coding-agent/session/session-manager";
import { TempDir } from "@oh-my-pi/pi-utils";

const zeroUsage = {
	input: 0,
	output: 0,
	cacheRead: 0,
	cacheWrite: 0,
	totalTokens: 0,
	cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
} satisfies AssistantMessage["usage"];

describe("AgentSession tool-call loop guard", () => {
	let tempDir: TempDir;
	let authStorage: AuthStorage;
	let session: AgentSession | undefined;

	beforeEach(async () => {
		tempDir = TempDir.createSync("@pi-tool-call-loop-guard-");
		authStorage = await AuthStorage.create(path.join(tempDir.path(), "auth.db"));
		authStorage.keys.setRuntime("openai", "openai-test-key");
	});

	afterEach(async () => {
		await session?.dispose();
		authStorage.close();
		tempDir.removeSync();
	});

	it("injects a hidden redirect before the next model call", async () => {
		const model = createMockModel({ provider: "openai", id: "gpt-test" }).model;
		const modelRegistry = new ModelRegistry(authStorage);
		const contexts: Context[] = [];
		const bashTool: AgentTool = {
			name: "bash",
			label: "Bash",
			description: "Mock bash tool",
			parameters: type({ "command?": "string" }),
			execute: async () => ({ content: [{ type: "text" as const, text: "1263 passed, 4 skipped" }] }),
		};
		let callCount = 0;
		const agent = new Agent({
			getApiKey: () => "test-key",
			initialState: { model, systemPrompt: ["Test"], tools: [bashTool], messages: [] },
			convertToLlm,
			streamFn: (_model, context) => {
				contexts.push(context);
				const toolCallTurn = callCount < 2;
				const toolCallId = `tc-${callCount}`;
				callCount++;
				const message: AssistantMessage = toolCallTurn
					? {
							role: "assistant",
							content: [{ type: "toolCall", id: toolCallId, name: "bash", arguments: { command: "pytest -q" } }],
							api: model.api,
							provider: model.provider,
							model: model.id,
							usage: zeroUsage,
							stopReason: "toolUse",
							timestamp: Date.now(),
						}
					: {
							role: "assistant",
							content: [{ type: "text", text: "Stopped repeating." }],
							api: model.api,
							provider: model.provider,
							model: model.id,
							usage: zeroUsage,
							stopReason: "stop",
							timestamp: Date.now(),
						};
				const stream = new AssistantMessageEventStream();
				queueMicrotask(() => {
					stream.push({ type: "start", partial: message });
					stream.push({ type: "done", reason: toolCallTurn ? "toolUse" : "stop", message });
				});
				return stream;
			},
		});
		const settings = Settings.isolated({
			"compaction.enabled": false,
			"todo.enabled": false,
			"model.toolCallLoopGuard.enabled": true,
			"model.toolCallLoopGuard.threshold": 2,
			"model.toolCallLoopGuard.exemptTools": ["wait"],
		});
		settings.setModelRole("default", `${model.provider}/${model.id}`);
		session = new AgentSession({
			agent,
			sessionManager: SessionManager.inMemory(tempDir.path()),
			settings,
			modelRegistry,
			toolRegistry: new Map([[bashTool.name, bashTool]]),
		});

		await session.prompt("run checks");
		await session.waitForIdle();

		expect(contexts).toHaveLength(3);
		expect(JSON.stringify(contexts[2]!.messages)).toContain("tool_call_loop_detected");
		expect(JSON.stringify(contexts[2]!.messages)).toContain("1263 passed, 4 skipped");
		const redirects = session.agent.state.messages.filter(
			(message): message is CustomMessage =>
				message.role === "custom" && message.customType === "tool-call-loop-redirect",
		);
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
		{
			scenario: "other tool command",
			command: "mcp__other_tool --json {}",
			exempt: "mcp__peers_wait",
			redirects: 1,
		},
		{
			scenario: "plain shell command",
			command: "git status",
			exempt: "mcp__peers_wait",
			redirects: 1,
		},
		{
			scenario: "reserved shell command",
			command: "grep -r toolCommands",
			exempt: "grep",
			redirects: 1,
		},
		{
			scenario: "transport exemption",
			command: "git status",
			exempt: "bash",
			redirects: 0,
		},
	])("applies loop exemptions to $scenario", async ({ command, exempt, redirects }) => {
		const tool: AgentTool = {
			name: "bash",
			label: "Bash",
			description: "Mock command transport",
			parameters: type({ "command?": "string" }),
			execute: async () => ({ content: [{ type: "text", text: "No new results" }] }),
		};
		const mock = createMockModel({
			provider: "openai",
			responses: [
				{ content: [{ type: "toolCall", name: "bash", arguments: { command } }] },
				{ content: [{ type: "toolCall", name: "bash", arguments: { command } }] },
				{ content: ["Finished waiting."] },
			],
		});
		const settings = Settings.isolated({
			"compaction.enabled": false,
			"todo.enabled": false,
			"model.toolCallLoopGuard.enabled": true,
			"model.toolCallLoopGuard.threshold": 2,
			"model.toolCallLoopGuard.exemptTools": [exempt],
		});
		settings.setModelRole("default", `${mock.provider}/${mock.id}`);
		session = new AgentSession({
			agent: new Agent({
				getApiKey: () => "test-key",
				initialState: { model: mock, systemPrompt: ["Test"], tools: [tool], messages: [] },
				convertToLlm,
				streamFn: mock.stream,
			}),
			sessionManager: SessionManager.inMemory(tempDir.path()),
			settings,
			modelRegistry: new ModelRegistry(authStorage),
			toolRegistry: new Map([["bash", tool]]),
		});

		await session.prompt("wait for results");
		await session.waitForIdle();

		expect(mock.calls).toHaveLength(3);
		expect(session.agent.state.messages.filter(message => message.role === "toolResult")).toHaveLength(2);
		expect(
			session.agent.state.messages.filter(
				message => message.role === "custom" && message.customType === "tool-call-loop-redirect",
			),
		).toHaveLength(redirects);
	});

	it("exempts repeated vibe_wait calls by default (issue #15011)", async () => {
		const tool: AgentTool = {
			name: "vibe_wait",
			label: "Vibe Wait",
			description: "Mock vibe wait",
			parameters: type({ "sessions?": "string[]", "timeout?": "number" }),
			execute: async () => ({ content: [{ type: "text", text: "Still running" }] }),
		};
		const args = { sessions: ["worker"], timeout: 600 };
		const mock = createMockModel({
			provider: "openai",
			responses: [
				{ content: [{ type: "toolCall", name: "vibe_wait", arguments: args }] },
				{ content: [{ type: "toolCall", name: "vibe_wait", arguments: args }] },
				{ content: [{ type: "toolCall", name: "vibe_wait", arguments: args }] },
				{ content: ["Worker finished."] },
			],
		});
		const settings = Settings.isolated({
			"compaction.enabled": false,
			"todo.enabled": false,
			"model.toolCallLoopGuard.enabled": true,
			"model.toolCallLoopGuard.threshold": 2,
		});
		settings.setModelRole("default", `${mock.provider}/${mock.id}`);
		session = new AgentSession({
			agent: new Agent({
				getApiKey: () => "test-key",
				initialState: { model: mock, systemPrompt: ["Test"], tools: [tool], messages: [] },
				convertToLlm,
				streamFn: mock.stream,
			}),
			sessionManager: SessionManager.inMemory(tempDir.path()),
			settings,
			modelRegistry: new ModelRegistry(authStorage),
			toolRegistry: new Map([["vibe_wait", tool]]),
		});

		await session.prompt("wait for the worker");
		await session.waitForIdle();

		expect(mock.calls).toHaveLength(4);
		expect(
			session.agent.state.messages.filter(
				message => message.role === "custom" && message.customType === "tool-call-loop-redirect",
			),
		).toHaveLength(0);
	});

	it("redirects a streak of varied calls to tools that do not exist (issue #10876)", async () => {
		const tool: AgentTool = {
			name: "write",
			label: "Write",
			description: "Mock write tool",
			parameters: type({ "path?": "string" }),
			execute: async () => ({ content: [{ type: "text", text: "written" }] }),
		};
		const mock = createMockModel({
			provider: "openai",
			responses: [
				{ content: [{ type: "toolCall", name: "wri", arguments: { path: "a.txt" } }] },
				{ content: [{ type: "toolCall", name: "ed", arguments: { path: "b.txt" } }] },
				{ content: ["Stopped guessing tool names."] },
			],
		});
		const settings = Settings.isolated({
			"compaction.enabled": false,
			"todo.enabled": false,
			"model.toolCallLoopGuard.enabled": true,
			"model.toolCallLoopGuard.threshold": 2,
			"model.toolCallLoopGuard.exemptTools": [],
		});
		settings.setModelRole("default", `${mock.provider}/${mock.id}`);
		session = new AgentSession({
			agent: new Agent({
				getApiKey: () => "test-key",
				initialState: { model: mock, systemPrompt: ["Test"], tools: [tool], messages: [] },
				convertToLlm,
				streamFn: mock.stream,
			}),
			sessionManager: SessionManager.inMemory(tempDir.path()),
			settings,
			modelRegistry: new ModelRegistry(authStorage),
			toolRegistry: new Map([["write", tool]]),
		});

		await session.prompt("write the files");
		await session.waitForIdle();

		expect(mock.calls).toHaveLength(3);
		const redirects = session.agent.state.messages.filter(
			(message): message is CustomMessage =>
				message.role === "custom" && message.customType === "tool-call-loop-redirect",
		);
		expect(redirects).toHaveLength(1);
		expect(redirects[0]!.details).toMatchObject({ kind: "unresolved_tool_call", toolName: "ed", count: 2 });
		expect(JSON.stringify(redirects[0]!.content)).toContain("tools that do not exist");
	});

	it("redirects a multi-turn cycle and names its steps", async () => {
		const tool: AgentTool = {
			name: "bash",
			label: "Bash",
			description: "Mock bash tool",
			parameters: type({ "command?": "string" }),
			execute: async () => ({ content: [{ type: "text", text: "same output" }] }),
		};
		const make = { content: [{ type: "toolCall" as const, name: "bash", arguments: { command: "make" } }] };
		const status = { content: [{ type: "toolCall" as const, name: "bash", arguments: { command: "git status" } }] };
		const mock = createMockModel({
			provider: "openai",
			responses: [make, status, make, status, { content: ["Changed approach."] }],
		});
		const settings = Settings.isolated({
			"compaction.enabled": false,
			"todo.enabled": false,
			"model.toolCallLoopGuard.enabled": true,
			"model.toolCallLoopGuard.threshold": 5,
			"model.toolCallLoopGuard.maxCyclePeriod": 8,
			"model.toolCallLoopGuard.cycleRepeats": 2,
			"model.toolCallLoopGuard.exemptTools": [],
		});
		settings.setModelRole("default", `${mock.provider}/${mock.id}`);
		session = new AgentSession({
			agent: new Agent({
				getApiKey: () => "test-key",
				initialState: { model: mock, systemPrompt: ["Test"], tools: [tool], messages: [] },
				convertToLlm,
				streamFn: mock.stream,
			}),
			sessionManager: SessionManager.inMemory(tempDir.path()),
			settings,
			modelRegistry: new ModelRegistry(authStorage),
			toolRegistry: new Map([["bash", tool]]),
		});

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
			authStorage.keys.setRuntime("anthropic", "test-key");
			const model = getBundledModel("anthropic", "claude-sonnet-4-5");
			if (!model) throw new Error("Expected claude-sonnet-4-5 model to exist");
			const bashTool: AgentTool = {
				name: "bash",
				label: "Bash",
				description: "Mock bash tool",
				parameters: type({ "command?": "string" }),
				execute: async () => ({ content: [{ type: "text" as const, text: "1263 passed, 4 skipped" }] }),
			};
			const contexts: Context[] = [];
			let callCount = 0;
			const agent = new Agent({
				getApiKey: () => "test-key",
				initialState: { model, systemPrompt: ["Test"], tools: [bashTool], messages: [] },
				convertToLlm,
				streamFn: (_model, context) => {
					contexts.push(context);
					const index = callCount++;
					const toolCallTurn = index < 4;
					const message: AssistantMessage = {
						role: "assistant",
						content: toolCallTurn
							? [{ type: "toolCall", id: `tc-${index}`, name: "bash", arguments: { command: "pytest -q" } }]
							: [{ type: "text", text: "Stopped repeating." }],
						api: model.api,
						provider: model.provider,
						model: model.id,
						usage: zeroUsage,
						stopReason: toolCallTurn ? "toolUse" : "stop",
						timestamp: Date.now(),
					};
					const stream = new AssistantMessageEventStream();
					queueMicrotask(() => {
						stream.push({ type: "start", partial: message });
						stream.push({ type: "done", reason: toolCallTurn ? "toolUse" : "stop", message });
					});
					return stream;
				},
			});
			const settings = Settings.isolated({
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
			});
			settings.setModelRole("default", `${model.provider}/${model.id}`);
			session = new AgentSession({
				agent,
				sessionManager: SessionManager.inMemory(tempDir.path()),
				settings,
				modelRegistry: new ModelRegistry(authStorage),
				toolRegistry: new Map([[bashTool.name, bashTool]]),
			});
			return { session, contexts };
		}

		it("compacts the context when the loop trips again", async () => {
			const compactSpy = spyOn(compactionModule, "compact").mockImplementation(async preparation => ({
				summary: "LOOP-COMPACTED",
				shortSummary: undefined,
				firstKeptEntryId: preparation.firstKeptEntryId,
				tokensBefore: preparation.tokensBefore,
				details: {},
			}));
			try {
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
			} finally {
				compactSpy.mockRestore();
			}
		});

		it("keeps redirecting without compaction when compactOnRepeat is off", async () => {
			const compactSpy = spyOn(compactionModule, "compact");
			try {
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
			} finally {
				compactSpy.mockRestore();
			}
		});
	});
});
