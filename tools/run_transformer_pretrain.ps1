# Full IITB transformer pretraining (30 epochs, ~55 min). Logs to transformer_pretrain_log.txt.
Set-Location "C:\Users\haris\Desktop\day1-hands-on"
& ".venv\Scripts\python.exe" -m nbconvert --to notebook --execute day1-transformer-iitb-pretrain.ipynb --output day1-transformer-iitb-pretrain_executed.ipynb --ExecutePreprocessor.kernel_name=day1-gpu --ExecutePreprocessor.timeout=-1 *> transformer_pretrain_log.txt
"done $(Get-Date)" | Out-File transformer_done.txt
