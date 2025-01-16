import os

import requests

REPLOGLE_URL = (
    "https://insitro-research-2023-sams-vae.s3.amazonaws.com/data/replogle.h5ad"
)


def download_replogle_dataset(force: bool = False):
    cache_dir = os.environ.get("SAMS_VAE_DATASET_DIR", "datasets")
    path = os.path.join(cache_dir, "replogle.h5ad")
    is_cached = os.path.exists(path)
    if not force and not is_cached:
        os.makedirs(cache_dir, exist_ok=True)

        # Use requests to download the file
        response = requests.get(REPLOGLE_URL, stream=True, timeout=10)
        response.raise_for_status()  # Raise an error for HTTP issues

        with open(path, "wb") as file:
            for chunk in response.iter_content(chunk_size=8192):
                file.write(chunk)

    return path
