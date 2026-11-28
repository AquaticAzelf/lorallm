import { createServer } from "node:http";

export async function startMockServer({ toolName = "search_web", args = { query: "pi harness test" }, finalText = "Stage 0 ok" } = {}) {
  let calls = 0;
  const server = createServer((req, res) => {
    const path = String(req.url ?? "").split("?")[0];
    const send = (status, body) => {
      res.writeHead(status, { "content-type": "application/json" });
      res.end(JSON.stringify(body));
    };

    if (req.method === "GET" && (path === "/v1/models" || path === "/models")) {
      return send(200, {
        object: "list",
        data: [{ id: "kokomi-q4", object: "model" }],
      });
    }

    if (req.method === "POST" && (path === "/v1/chat/completions" || path === "/chat/completions")) {
      let raw = "";
      req.on("data", (chunk) => { raw += chunk; });
      req.on("end", () => {
        let payload;
        try {
          payload = JSON.parse(raw || "{}");
        } catch {
          return send(400, { error: "invalid json" });
        }

        calls += 1;
        const makeToolCall = calls === 1 && toolName !== null;
        const message = makeToolCall
          ? {
              role: "assistant",
              content: null,
              tool_calls: [
                {
                  id: "call_mock",
                  type: "function",
                  function: { name: toolName, arguments: JSON.stringify(args) },
                },
              ],
            }
          : { role: "assistant", content: finalText };

        if (payload.stream) {
          res.writeHead(200, {
            "content-type": "text/event-stream",
            "cache-control": "no-cache",
            connection: "keep-alive",
          });
          const delta = makeToolCall
            ? {
                role: "assistant",
                tool_calls: [
                  {
                    index: 0,
                    id: "call_mock",
                    type: "function",
                    function: { name: toolName, arguments: JSON.stringify(args) },
                  },
                ],
              }
            : { role: "assistant", content: finalText };
          const chunk = {
            id: "chatcmpl-mock",
            object: "chat.completion.chunk",
            created: 0,
            model: "kokomi-q4",
            choices: [
              { index: 0, delta, finish_reason: makeToolCall ? "tool_calls" : "stop" },
            ],
          };
          res.write(`data: ${JSON.stringify(chunk)}\n\n`);
          res.write("data: [DONE]\n\n");
          return res.end();
        }

        return send(200, {
          id: "chatcmpl-mock",
          object: "chat.completion",
          created: 0,
          model: "kokomi-q4",
          choices: [
            {
              index: 0,
              message,
              finish_reason: makeToolCall ? "tool_calls" : "stop",
            },
          ],
          usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
        });
      });
      return;
    }

    return send(404, { error: "not found" });
  });

  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  const { port } = server.address();
  return {
    url: `http://127.0.0.1:${port}`,
    close: () => new Promise((resolve) => server.close(resolve)),
  };
}
