import { test } from "node:test";
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { mkdtempSync, writeFileSync, readFileSync, existsSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { startMockServer } from "./mock-llama-server.mjs";

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), "../..");
const TOOLS = "search_web,read_url_content,find_text_in_url_content,summarize_url_content,web_fetch,notes_read,notes_write,memory_recall,memory_remember,current_time";

function findPiCli() {
  const roots = [
    join(dirname(process.execPath), "node_modules"),
    join(process.env.APPDATA ?? "", "npm/node_modules"),
  ];
  for (const root of roots) {
    const cli = join(root, "@earendil-works/pi-coding-agent/dist/bundle/cli.js");
    if (existsSync(cli)) return cli;
  }
  return null;
}

function runPi(args, env) {
  return new Promise((resolveRun, reject) => {
    const child = spawn(process.execPath, args, {
      cwd: ROOT,
      env,
      stdio: ["ignore", "pipe", "pipe"],
    });
    let out = "";
    let err = "";
    child.stdout.on("data", (c) => { out += c; });
    child.stderr.on("data", (c) => { err += c; });
    const timer = setTimeout(() => {
      child.kill();
      reject(new Error(`pi timed out; stdout=${out.slice(-500)} stderr=${err.slice(-500)}`));
    }, 30000);
    child.on("error", (e) => { clearTimeout(timer); reject(e); });
    child.on("close", (status) => {
      clearTimeout(timer);
      resolveRun({ status, stdout: out, stderr: err });
    });
  });
}

test("Stage 0: Pi starts with the harness flags and executes a native tool call", { timeout: 90000 }, async (t) => {
  const cli = findPiCli();
  if (!cli) return t.skip("Pi CLI not installed");

  const server = await startMockServer({ toolName: "current_time", args: {}, finalText: "Stage 0 ok" });
  const agentDir = mkdtempSync(join(tmpdir(), "kokomi-stage0-"));
  try {
    const models = JSON.parse(readFileSync(join(ROOT, "harness/models.template.json"), "utf8"));
    models.providers["kokomi-local"].baseUrl = server.url;
    writeFileSync(join(agentDir, "models.json"), JSON.stringify(models));
    writeFileSync(
      join(agentDir, "settings.json"),
      readFileSync(join(ROOT, "harness/settings.template.json"), "utf8"),
    );

    const args = [
      cli,
      "--agent-dir", agentDir,
      "-ne", "--no-mcp", "--no-session", "--offline", "--print",
      "--system-prompt", join(ROOT, "harness/system-prompt.md"),
      "-e", join(ROOT, "harness/extensions/permissions.ts"),
      "-e", join(ROOT, "harness/extensions/companion-tools.ts"),
      "-e", join(ROOT, "harness/extensions/state.ts"),
      "-e", join(ROOT, ".superpowers/kokomi-pi/packages/pi-web-search"),
      "-e", join(ROOT, ".superpowers/kokomi-pi/packages/pi-web-fetch/node_modules/pi-web-fetch/index.ts"),
      "--no-builtin-tools",
      "--tools", TOOLS,
      "--model", "kokomi-local/kokomi-q4",
      "--api-key", "local",
      "What time is it?",
    ];
    const result = await runPi(args, { ...process.env, PI_CODING_AGENT_DIR: agentDir });
    const out = `${result.stdout}\n${result.stderr}`;
    assert.equal(result.status, 0, `pi exited ${result.status}: ${out.slice(-2000)}`);
    assert.match(out, /Stage 0 ok/);
    assert.ok(!/unknown tool|tool_not_allowed/i.test(out), out.slice(-2000));

    const audit = readFileSync(join(agentDir, "tools.log"), "utf8");
    assert.match(audit, /"tool":"current_time"/);
    assert.match(audit, /"decision":"allow"/);
  } finally {
    await server.close();
  }
});

test("Stage 0: blocked and unconfirmed calls are audited and not executed", { timeout: 90000 }, async (t) => {
  const cli = findPiCli();
  if (!cli) return t.skip("Pi CLI not installed");

  const cases = [
    { tool: "read_url_content", args: { url: "http://127.0.0.1/secret" }, reason: /domain_not_allowed|private_address/ },
    { tool: "notes_write", args: { name: "a.md", content: "x" }, reason: /user_declined/ },
  ];

  for (const { tool, args: toolArgs, reason } of cases) {
    const server = await startMockServer({ toolName: tool, args: toolArgs, finalText: "done" });
    const agentDir = mkdtempSync(join(tmpdir(), "kokomi-stage0-block-"));
    try {
      const models = JSON.parse(readFileSync(join(ROOT, "harness/models.template.json"), "utf8"));
      models.providers["kokomi-local"].baseUrl = server.url;
      writeFileSync(join(agentDir, "models.json"), JSON.stringify(models));
      const args = [
        cli, "--agent-dir", agentDir,
        "-ne", "--no-mcp", "--no-session", "--offline", "--print",
        "--system-prompt", join(ROOT, "harness/system-prompt.md"),
        "-e", join(ROOT, "harness/extensions/permissions.ts"),
        "-e", join(ROOT, "harness/extensions/companion-tools.ts"),
        "-e", join(ROOT, "harness/extensions/state.ts"),
        "-e", join(ROOT, ".superpowers/kokomi-pi/packages/pi-web-search"),
        "-e", join(ROOT, ".superpowers/kokomi-pi/packages/pi-web-fetch/node_modules/pi-web-fetch/index.ts"),
        "--no-builtin-tools", "--tools", TOOLS,
        "--model", "kokomi-local/kokomi-q4", "--api-key", "local",
        "Try it.",
      ];
      const result = await runPi(args, { ...process.env, PI_CODING_AGENT_DIR: agentDir });
      assert.equal(result.status, 0, `${result.stderr.slice(-1000)}`);
      const audit = readFileSync(join(agentDir, "tools.log"), "utf8");
      assert.match(audit, new RegExp(`"tool":"${tool}"`));
      assert.match(audit, /"decision":"block"/);
      assert.match(audit, reason);
    } finally {
      await server.close();
    }
  }
});
