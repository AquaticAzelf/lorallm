# Launches the Kokomi companion host: stock Pi + our extensions + pinned web packages.
$repoRoot = Split-Path -Parent $PSScriptRoot
$agentDir = Join-Path $repoRoot ".superpowers/kokomi-pi/agent"
$packageDir = Join-Path $repoRoot ".superpowers/kokomi-pi/packages"
$systemPrompt = Join-Path $PSScriptRoot "system-prompt.md"

New-Item -ItemType Directory -Force -Path $agentDir | Out-Null
New-Item -ItemType Directory -Force -Path $packageDir | Out-Null

$modelsDest = Join-Path $agentDir "models.json"
if (-not (Test-Path $modelsDest)) {
    Copy-Item (Join-Path $PSScriptRoot "models.template.json") $modelsDest
}

$settingsTemplate = Join-Path $PSScriptRoot "settings.template.json"
$settingsDest = Join-Path $agentDir "settings.json"
if ((Test-Path $settingsTemplate) -and -not (Test-Path $settingsDest)) {
    Copy-Item $settingsTemplate $settingsDest
}

& pi `
  --agent-dir $agentDir `
  -ne `
  --no-mcp `
  --system-prompt $systemPrompt `
  -e (Join-Path $PSScriptRoot "extensions/permissions.ts") `
  -e (Join-Path $PSScriptRoot "extensions/companion-tools.ts") `
  -e (Join-Path $PSScriptRoot "extensions/state.ts") `
  -e (Join-Path $PSScriptRoot "extensions/memory.ts") `
  -e (Join-Path $packageDir "pi-web-search") `
  -e (Join-Path $packageDir "pi-web-fetch/node_modules/pi-web-fetch/index.ts") `
  --no-builtin-tools `
  --tools search_web,read_url_content,find_text_in_url_content,summarize_url_content,web_fetch,notes_read,notes_write,memory_recall,memory_remember,current_time `
  --model kokomi-local/kokomi-q4 `
  --api-key local `
  @args
