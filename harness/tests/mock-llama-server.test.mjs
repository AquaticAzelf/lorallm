import { test } from "node:test";
import assert from "node:assert/strict";
import { startMockServer } from "./mock-llama-server.mjs";

test("mock endpoint lists kokomi-q4 and returns a native search_web tool call", async () => {
  const server = await startMockServer();
  try {
    const models = await fetch(`${server.url}/v1/models`);
    assert.equal(models.status, 200);
    const list = await models.json();
    assert.ok(list.data.some((m) => m.id === "kokomi-q4"));

    const response = await fetch(`${server.url}/v1/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ model: "kokomi-q4", messages: [] }),
    });
    const body = await response.json();
    const call = body.choices[0].message.tool_calls[0];
    assert.equal(call.function.name, "search_web");
    assert.deepEqual(JSON.parse(call.function.arguments), { query: "pi harness test" });
  } finally {
    await server.close();
  }
});
