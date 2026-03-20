import { describe, expect, it, vi } from "vitest";
import { createHookRunner } from "./hooks.js";
import { createMockPluginRegistry } from "./hooks.test-helpers.js";

describe("llm hook runner methods", () => {
  it("runBeforeLlmCall returns the first block decision in priority order", async () => {
    const highPriority = vi.fn().mockResolvedValue({
      block: true,
      blockReason: "unsafe prompt",
    });
    const lowPriority = vi.fn().mockResolvedValue({
      block: false,
      blockReason: "should not win",
    });
    const registry = createMockPluginRegistry([
      { hookName: "before_llm_call", handler: lowPriority },
      { hookName: "before_llm_call", handler: highPriority },
    ]);
    registry.typedHooks[0].priority = 0;
    registry.typedHooks[1].priority = 100;
    const runner = createHookRunner(registry);

    const result = await runner.runBeforeLlmCall(
      {
        runId: "run-1",
        sessionId: "session-1",
        provider: "openai",
        model: "gpt-5",
        senderLabel: "Alice",
        senderName: "Alice",
        senderUsername: "alice",
        systemPrompt: "be careful",
        prompt: "hello",
        historyMessages: [],
        imagesCount: 0,
      },
      {
        agentId: "main",
        sessionId: "session-1",
      },
    );

    expect(result).toEqual({
      block: true,
      blockReason: "unsafe prompt",
    });
    expect(highPriority).toHaveBeenCalledWith(
      expect.objectContaining({
        senderLabel: "Alice",
        senderName: "Alice",
        senderUsername: "alice",
      }),
      expect.anything(),
    );
  });

  it("runLlmInput invokes registered llm_input hooks", async () => {
    const handler = vi.fn();
    const registry = createMockPluginRegistry([{ hookName: "llm_input", handler }]);
    const runner = createHookRunner(registry);

    await runner.runLlmInput(
      {
        runId: "run-1",
        sessionId: "session-1",
        provider: "openai",
        model: "gpt-5",
        systemPrompt: "be helpful",
        prompt: "hello",
        historyMessages: [],
        imagesCount: 0,
      },
      {
        agentId: "main",
        sessionId: "session-1",
      },
    );

    expect(handler).toHaveBeenCalledWith(
      expect.objectContaining({ runId: "run-1", prompt: "hello" }),
      expect.objectContaining({ sessionId: "session-1" }),
    );
  });

  it("runLlmOutput invokes registered llm_output hooks", async () => {
    const handler = vi.fn();
    const registry = createMockPluginRegistry([{ hookName: "llm_output", handler }]);
    const runner = createHookRunner(registry);

    await runner.runLlmOutput(
      {
        runId: "run-1",
        sessionId: "session-1",
        provider: "openai",
        model: "gpt-5",
        assistantTexts: ["hi"],
        lastAssistant: { role: "assistant", content: "hi" },
        usage: {
          input: 10,
          output: 20,
          total: 30,
        },
      },
      {
        agentId: "main",
        sessionId: "session-1",
      },
    );

    expect(handler).toHaveBeenCalledWith(
      expect.objectContaining({ runId: "run-1", assistantTexts: ["hi"] }),
      expect.objectContaining({ sessionId: "session-1" }),
    );
  });

  it("hasHooks returns true for registered llm hooks", () => {
    const registry = createMockPluginRegistry([{ hookName: "before_llm_call", handler: vi.fn() }]);
    const runner = createHookRunner(registry);

    expect(runner.hasHooks("before_llm_call")).toBe(true);
    expect(runner.hasHooks("llm_input")).toBe(false);
    expect(runner.hasHooks("llm_output")).toBe(false);
  });
});
