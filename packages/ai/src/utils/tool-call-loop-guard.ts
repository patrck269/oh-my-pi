import { INTENT_FIELD } from "@oh-my-pi/pi-wire";
import type { AssistantMessage, ToolCall, ToolResultMessage } from "../types";

const LEGACY_INTENT_FIELD = "__intent";
const RESULT_SUMMARY_LIMIT = 200;
const ARGUMENT_SUMMARY_LIMIT = 400;
/** Per-call argument budget when a cycle detection lists every turn of the cycle. */
const CYCLE_STEP_ARGUMENT_LIMIT = 120;
const PATH_ARGUMENT_KEY =
	/(?:^|[_-])(?:paths?|files?|filepaths?|filenames?|dirs?|directories?|cwd|urls?|uris?)(?:[_-]|$)/i;
/** Argument keys whose changing value advances through a result set instead of repeating it. */
const PROGRESS_ARGUMENT_KEY =
	/(?:^|[_-])(?:skip|offset|limit|page(?:num|index|size)?|cursor|since|before|after|start|from|first|take)(?:[_-]|$)/i;
/** A whitespace-delimited token that names a distinct filesystem target. Digits inside it stay. */
const PATH_LIKE_TOKEN = /[/\\]|\.[A-Za-z0-9_-]{1,8}$/;

/** Runtime settings for cross-turn tool-call repetition detection. */
export interface ToolCallLoopGuardOptions {
	readonly threshold: number;
	readonly exemptTools: readonly string[];
	/**
	 * Longest turn sequence (in turns) the cycle detector looks for. Below 2,
	 * or absent, cycle detection is off; period 1 is the consecutive rule.
	 */
	readonly maxCyclePeriod?: number;
	/** Back-to-back repetitions of one turn sequence that count as a cycle (at least 2). */
	readonly cycleRepeats?: number;
	/** Lets transport calls inherit an exemption from their dispatched tool without exempting the transport itself. */
	readonly exemptionAlias?: (call: ToolCall) => string | undefined;
}

/** A completed assistant turn plus the tool results it produced. */
export interface ToolCallLoopTurn {
	readonly message: AssistantMessage;
	readonly toolResults: readonly ToolResultMessage[];
	/** The turn also delivered context outside its tool results (extension `additionalContext`). */
	readonly injectedContext?: boolean;
	/** Calls that named no tool the harness could resolve, so nothing ran. */
	readonly unresolvedToolCallIds?: readonly string[];
}

/**
 * Details needed to steer the model away from a tool-call loop.
 *
 * `repeated_tool_call`: the same calls repeated across consecutive turns.
 * `unresolved_tool_call`: consecutive turns called only tools that do not
 * exist, whatever their names or arguments; the reported call is the latest.
 * `tool_call_cycle`: the latest turns repeat one sequence of `period` turns
 * `count` times back to back; the reported call is from the latest turn.
 */
export interface RepeatedToolCallDetection {
	readonly kind: "repeated_tool_call" | "unresolved_tool_call" | "tool_call_cycle";
	readonly toolName: string;
	readonly count: number;
	readonly resultSummary: string;
	readonly argumentsSummary: string;
	/** `tool_call_cycle` only: turns in one repetition of the cycle. */
	readonly period?: number;
	/** `tool_call_cycle` only: one repetition, oldest turn first; each entry lists that turn's calls. */
	readonly cycle?: readonly string[];
}

/** One counted turn in the cycle detector's history. */
interface CycleTurn {
	readonly hash: string;
	readonly calls: readonly ToolCall[];
}

function canonicalizeToolCallValue(value: unknown): unknown {
	if (Array.isArray(value)) {
		return value.map(item => canonicalizeToolCallValue(item));
	}
	if (!value || typeof value !== "object") {
		return value;
	}

	const input = value as Record<string, unknown>;
	const output: Record<string, unknown> = {};
	for (const key of Object.keys(input).sort()) {
		if (key === INTENT_FIELD || key === LEGACY_INTENT_FIELD) continue;
		output[key] = canonicalizeToolCallValue(input[key]);
	}
	return output;
}

/** Erases digits in prose-like strings while keeping path-like tokens verbatim. */
function normalizeStringDigits(value: string): string {
	return value
		.split(/(\s+)/)
		.map(part => (PATH_LIKE_TOKEN.test(part) ? part : part.replace(/\d+/g, "<n>")))
		.join("");
}

function normalizeToolCallValue(value: unknown, key?: string): unknown {
	if (Array.isArray(value)) {
		return value.map(item => normalizeToolCallValue(item, key));
	}
	const snakeKey = key?.replace(/([a-z0-9])([A-Z])/g, "$1_$2");
	const verbatimValue =
		snakeKey !== undefined && (PATH_ARGUMENT_KEY.test(snakeKey) || PROGRESS_ARGUMENT_KEY.test(snakeKey));
	if (typeof value === "string") {
		return ["string", verbatimValue ? value : normalizeStringDigits(value)];
	}
	if (typeof value === "number") return verbatimValue ? value : ["number"];
	if (!value || typeof value !== "object") {
		return value;
	}

	const input = value as Record<string, unknown>;
	const output: Record<string, unknown> = {};
	for (const key of Object.keys(input).sort()) {
		if (key === INTENT_FIELD || key === LEGACY_INTENT_FIELD) continue;
		output[key] = normalizeToolCallValue(input[key], key);
	}
	return output;
}

function normalizeAssistantText(message: AssistantMessage): string {
	const textParts: string[] = [];
	for (const part of message.content) {
		if (part.type === "text") textParts.push(part.text);
	}
	return textParts.join(" ").replace(/\s+/g, " ").trim();
}

function summarizeText(text: string, limit: number): string {
	let summary = text.replace(/\s+/g, " ").trim();
	if (summary.length > limit) {
		summary = `${summary.slice(0, limit)}…`;
	}
	return summary;
}

function summarizeToolResult(toolResults: readonly ToolResultMessage[], toolCallId: string): string {
	const result = toolResults.find(candidate => candidate.toolCallId === toolCallId);
	if (!result) return "";

	const textParts: string[] = [];
	for (const block of result.content) {
		if (block.type === "text") {
			textParts.push(block.text);
		}
	}
	return summarizeText(textParts.join("\n"), RESULT_SUMMARY_LIMIT);
}

/**
 * Detects tool-call loops across model turns: consecutive identical calls,
 * consecutive turns whose every call failed to resolve to a tool, and a
 * sequence of several turns repeated back to back.
 */
export class ToolCallLoopGuard {
	#threshold: number;
	#exemptTools: ReadonlySet<string>;
	#exemptionAlias: ((call: ToolCall) => string | undefined) | undefined;
	#maxCyclePeriod: number;
	#cycleRepeats: number;
	/** Turns the cycle detector keeps: the longest period times the repetitions; 0 when it is off. */
	#cycleWindow: number;
	#cycleHistory: CycleTurn[] = [];
	#lastHash: string | undefined;
	#count = 0;
	#lastNormalizedHash: string | undefined;
	#lastAssistantText: string | undefined;
	#unresolvedCount = 0;

	/** Keeps transport-specific exemption policy outside the shared repetition detector. */
	constructor(options: ToolCallLoopGuardOptions) {
		this.#threshold = Math.max(1, Math.trunc(options.threshold));
		this.#exemptTools = new Set(options.exemptTools);
		this.#exemptionAlias = options.exemptionAlias;
		this.#maxCyclePeriod = Math.trunc(options.maxCyclePeriod ?? 0);
		this.#cycleRepeats = Math.max(2, Math.trunc(options.cycleRepeats ?? 2));
		this.#cycleWindow = this.#maxCyclePeriod >= 2 ? this.#maxCyclePeriod * this.#cycleRepeats : 0;
	}

	/** Forgets every streak and the cycle history, as at a context boundary. */
	reset(): void {
		this.#lastHash = undefined;
		this.#count = 0;
		this.#lastNormalizedHash = undefined;
		this.#lastAssistantText = undefined;
		this.#unresolvedCount = 0;
		this.#cycleHistory.length = 0;
	}

	/** Applies the same exemption policy when counting turns and choosing the reported call. */
	#isExempt(call: ToolCall): boolean {
		if (this.#exemptTools.has(call.name)) return true;
		const alias = this.#exemptionAlias?.(call);
		return alias !== undefined && this.#exemptTools.has(alias);
	}

	/** A poll flagged `noop` is an ordinary call even when its tool is exempt, so an empty poll loop still trips the guard. */
	#isExemptCall(call: ToolCall, toolResults: readonly ToolResultMessage[]): boolean {
		return this.#isExempt(call) && toolResults.find(result => result.toolCallId === call.id)?.noop !== true;
	}

	/** Records one completed turn and reports repetitions at or beyond the threshold. */
	recordTurn(turn: ToolCallLoopTurn): RepeatedToolCallDetection | null {
		const toolCalls = turn.message.content.filter((part): part is ToolCall => part.type === "toolCall");
		if (toolCalls.length === 0) {
			this.reset();
			return null;
		}
		const unresolvedIds = turn.unresolvedToolCallIds;
		if (unresolvedIds !== undefined && toolCalls.every(tc => unresolvedIds.includes(tc.id))) {
			// Nothing ran, so no state changed: varying the missing name or its
			// arguments is still no progress. Exemptions cover real polling
			// tools; a call that resolved to nothing polls nothing.
			this.#unresolvedCount++;
		} else if (toolCalls.every(tc => this.#isExemptCall(tc, turn.toolResults))) {
			// An exempt poll its tool flagged useless (a wait that elapsed or found
			// nothing to wait for) is skipped, so alternating it with a repeated call
			// cannot hide the loop. Any other exempt turn, failures included, may have
			// changed state (finished jobs, a message, injected context), so it ends
			// the repetition. Both hold for cycles too.
			const idle =
				!turn.injectedContext &&
				toolCalls.every(tc => turn.toolResults.find(result => result.toolCallId === tc.id)?.useless === true);
			if (!idle) this.reset();
			return null;
		} else {
			this.#unresolvedCount = 0;
		}

		const canonicalCalls = toolCalls
			.map(tc => JSON.stringify([tc.name, canonicalizeToolCallValue(tc.arguments)]))
			.sort();
		const turnHash = JSON.stringify(canonicalCalls);
		const normalizedCalls = toolCalls
			.map(tc => JSON.stringify([tc.name, normalizeToolCallValue(tc.arguments)]))
			.sort();
		const normalizedHash = JSON.stringify(normalizedCalls);
		const assistantText = normalizeAssistantText(turn.message);
		// The normalized fingerprint only continues the run when the assistant's
		// own text repeats too, which keeps narration-varying iteration out of
		// the detector. Argument keys that name paths, files or URLs, and keys
		// that advance through a result set (skip, offset, cursor), keep their
		// values verbatim. Digits inside path-like tokens of free-form strings
		// (shell commands) stay too. Legitimate pagination and sweeps over
		// distinct files read as distinct turns.
		const normalizedRepeat =
			assistantText.length > 0 &&
			normalizedHash === this.#lastNormalizedHash &&
			assistantText === this.#lastAssistantText;
		if (turnHash === this.#lastHash || normalizedRepeat) {
			this.#count++;
		} else {
			this.#count = 1;
		}
		this.#lastHash = turnHash;
		this.#lastNormalizedHash = assistantText.length > 0 ? normalizedHash : undefined;
		this.#lastAssistantText = assistantText.length > 0 ? assistantText : undefined;
		const cyclePeriod = this.#recordCycleTurn(turnHash, toolCalls);

		// The unresolved streak wins a tie: "that tool does not exist" is the
		// corrective an identical miss needs, not "change the arguments".
		if (this.#unresolvedCount >= this.#threshold) {
			return this.#detection("unresolved_tool_call", toolCalls[toolCalls.length - 1]!, this.#unresolvedCount, turn);
		}
		const reportCall = toolCalls.find(tc => !this.#isExemptCall(tc, turn.toolResults)) ?? toolCalls[0]!;
		if (this.#count >= this.#threshold) {
			return this.#detection("repeated_tool_call", reportCall, this.#count, turn);
		}
		if (cyclePeriod === 0) return null;
		// One step per turn: every call of the turn with its shortened arguments.
		const cycle = this.#cycleHistory
			.slice(-cyclePeriod)
			.map(entry =>
				entry.calls
					.map(
						call =>
							`${call.name} ${summarizeText(JSON.stringify(canonicalizeToolCallValue(call.arguments)), CYCLE_STEP_ARGUMENT_LIMIT)}`,
					)
					.join("; "),
			);
		// A reported cycle must repeat in full again before it trips again.
		this.#cycleHistory.length = 0;
		return {
			...this.#detection("tool_call_cycle", reportCall, this.#cycleRepeats, turn),
			period: cyclePeriod,
			cycle,
		};
	}

	/**
	 * Appends a counted turn to the bounded cycle history and returns the
	 * shortest period (2 or more) whose last `period * cycleRepeats` turns are
	 * back-to-back repetitions of one sequence, or 0. A sequence of identical
	 * turns is the consecutive rule's, so it never counts as a cycle.
	 */
	#recordCycleTurn(hash: string, calls: readonly ToolCall[]): number {
		const window = this.#cycleWindow;
		if (window === 0) return 0;
		const history = this.#cycleHistory;
		history.push({ hash, calls });
		if (history.length > window) history.shift();
		const end = history.length;
		for (let period = 2; period <= this.#maxCyclePeriod; period++) {
			const span = period * this.#cycleRepeats;
			if (end < span) break;
			let repeats = true;
			for (let index = end - span + period; index < end; index++) {
				if (history[index]!.hash !== history[index - period]!.hash) {
					repeats = false;
					break;
				}
			}
			if (!repeats) continue;
			const first = history[end - period]!.hash;
			let uniform = true;
			for (let index = end - period + 1; index < end; index++) {
				if (history[index]!.hash !== first) {
					uniform = false;
					break;
				}
			}
			if (!uniform) return period;
		}
		return 0;
	}

	#detection(
		kind: RepeatedToolCallDetection["kind"],
		reportCall: ToolCall,
		count: number,
		turn: ToolCallLoopTurn,
	): RepeatedToolCallDetection {
		return {
			kind,
			toolName: reportCall.name,
			count,
			resultSummary: summarizeToolResult(turn.toolResults, reportCall.id),
			argumentsSummary: summarizeText(
				JSON.stringify(canonicalizeToolCallValue(reportCall.arguments)),
				ARGUMENT_SUMMARY_LIMIT,
			),
		};
	}
}
