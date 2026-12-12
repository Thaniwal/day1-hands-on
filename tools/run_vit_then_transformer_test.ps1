# Runs the Flickr8k ViT pretraining, then a 1-epoch timing test of the IITB transformer. Logs to *_log.txt.
Set-Location "C:\Users\haris\Desktop\day1-hands-on"
$py = ".venv\Scripts\python.exe"
& $py -m nbconvert --to notebook --execute day1-vit-flickr8k-pretrain.ipynb --output day1-vit-flickr8k-pretrain_executed.ipynb --ExecutePreprocessor.kernel_name=day1-gpu --ExecutePreprocessor.timeout=-1 *> vit_pretrain_log.txt
& $py -m nbconvert --to notebook --execute day1-transformer-iitb-pretrain.ipynb --output day1-transformer-iitb-pretrain_test_executed.ipynb --ExecutePreprocessor.kernel_name=day1-gpu --ExecutePreprocessor.timeout=-1 --allow-errors *> transformer_test_log.txt
"done $(Get-Date)" | Out-File chain_done.txt
