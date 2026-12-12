# 1) download Flickr30k now, 2) wait until the transformer training has finished, 3) pretrain the Flickr30k ViT.
Set-Location "C:\Users\haris\Desktop\day1-hands-on"
$py = ".venv\Scripts\python.exe"
& $py tools\download_flickr30k.py *> flickr30k_download_log.txt
while (-not (Test-Path "transformer_done.txt")) { Start-Sleep -Seconds 30 }
& $py -m nbconvert --to notebook --execute day1-vit-flickr30k-pretrain.ipynb --output day1-vit-flickr30k-pretrain_executed.ipynb --ExecutePreprocessor.kernel_name=day1-gpu --ExecutePreprocessor.timeout=-1 *> vit30k_pretrain_log.txt
"done $(Get-Date)" | Out-File vit30k_done.txt
