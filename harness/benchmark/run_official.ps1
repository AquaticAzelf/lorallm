# Official lightweight benchmarks: base vs best LoRA adapter.
$py = '.superpowers/train-venv/Scripts/python.exe'
$lm = '.superpowers/train-venv/Scripts/lm_eval.exe'
$base = 'C:\Users\Azelf\.cache\huggingface\hub\models--huihui-ai--Huihui-Qwen3.5-2B-abliterated\snapshots\b2e291a65f29a9b148981fa5299caea5d35bd4c8'
$adapter = '.superpowers/kokomi-pi/training-output/adapter_best'
$tasks = 'mmlu,arc_easy,hellaswag,winogrande'
$out = 'docs/official_benchmark'

foreach ($name in @('base','adapter')) {
    $args = @('--model','hf','--tasks',$tasks,'--limit','100','--batch_size','auto','--output_path',"$out/$name")
    if ($name -eq 'base') {
        $args += @('--model_args',"pretrained=$base,dtype=float16,device=cuda:0")
    } else {
        $args += @('--model_args',"pretrained=$base,peft=$adapter,dtype=float16,device=cuda:0")
    }
    Write-Host "RUNNING $name"
    & $lm @args 2>&1 | Select-Object -Last 25
}
