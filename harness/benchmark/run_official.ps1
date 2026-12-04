# Official lightweight benchmarks: base vs merged FP16 adapter (lm_eval 0.4.x).
param(
    [int]$Limit = 100,
    [string]$Tasks = 'mmlu_abstract_algebra,mmlu_anatomy,mmlu_college_biology,mmlu_computer_security,mmlu_world_religions,arc_easy,hellaswag,winogrande'
)

$py = '.superpowers/train-venv/Scripts/python.exe'
$lm = '.superpowers/train-venv/Scripts/lm_eval.exe'
$base = 'C:\Users\Azelf\.cache\huggingface\hub\models--huihui-ai--Huihui-Qwen3.5-2B-abliterated\snapshots\b2e291a65f29a9b148981fa5299caea5d35bd4c8'
$merged = '.superpowers/kokomi-pi/merged-fp16'
$out = 'docs/official_benchmark'
New-Item -ItemType Directory -Force -Path $out | Out-Null

foreach ($name in @('base', 'merged')) {
    $model = if ($name -eq 'base') { $base } else { $merged }
    Write-Host "RUNNING $name (limit=$Limit tasks=$Tasks)"
    & $lm run --model hf --tasks $Tasks --limit $Limit --batch_size auto --device cuda:0 `
        --model_args "pretrained=$model,dtype=float16,trust_remote_code=True" `
        --output_path "$out/$name/results_$name.json" 2>&1 | Select-Object -Last 30
    Write-Host "DONE $name (exit=$LASTEXITCODE)"
}
