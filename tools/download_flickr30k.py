# Downloads Flickr30k (captions CSV + 4.4 GB of photos) into data/flickr30k. CPU/network only.
import os, urllib.request
from torchvision.datasets.utils import download_and_extract_archive
DATA_DIR = "./data/flickr30k"
URL = "https://huggingface.co/datasets/nlphuji/flickr30k/resolve/main/"
os.makedirs(DATA_DIR, exist_ok=True)
if not os.path.exists(os.path.join(DATA_DIR, "flickr_annotations_30k.csv")):
    urllib.request.urlretrieve(URL + "flickr_annotations_30k.csv", os.path.join(DATA_DIR, "flickr_annotations_30k.csv"))
if not os.path.exists(os.path.join(DATA_DIR, "flickr30k-images")):
    download_and_extract_archive(URL + "flickr30k-images.zip", download_root=DATA_DIR)
print("photos:", len(os.listdir(os.path.join(DATA_DIR, "flickr30k-images"))))
