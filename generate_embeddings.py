from huggingface_hub import snapshot_download

snapshot_download("ylecun/mnist", local_dir="./data/images", repo_type="dataset")
snapshot_download(
    "mteb/free-spoken-digit-dataset", local_dir="./data/audio", repo_type="dataset"
)
