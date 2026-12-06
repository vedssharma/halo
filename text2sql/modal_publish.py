"""Uploads a trained checkpoint from the halo-runs Volume to a Hugging Face model repo, with text2sql/model_card.md as
its README. The checkpoint never leaves Modal's network, so no local disk is needed.

The upload needs a Hugging Face token with write access in a Modal secret, which you create yourself:

    modal secret create huggingface-write HF_TOKEN=<a write token from huggingface.co/settings/tokens>

Then:

    export MODAL_IMAGE_BUILDER_VERSION=2025.06
    modal run text2sql/modal_publish.py --repo vedssharma/gpt-oss-20b-text2sql-rft \\
        --checkpoint /mnt/halo/checkpoints/rft/checkpoint-113

The repo is created private if it does not exist; making it public is a separate, deliberate step.
"""

from pathlib import Path

import modal

VOLUME_ROOT = Path("/mnt/halo")
CARD = "/card/README.md"
SKIP = [
    "scheduler.pt",
    "README.md",
]  # the LR scheduler is training state; the trainer's README is replaced by the card

app = modal.App("halo-text2sql-publish")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
image = (
    modal.Image.debian_slim()
    .pip_install("huggingface_hub[hf_xet]>=0.34")
    .add_local_file(Path(__file__).parent / "model_card.md", CARD)
)


@app.function(
    image=image,
    volumes={str(VOLUME_ROOT): volume},
    secrets=[modal.Secret.from_name("huggingface-write")],
    cpu=8,
    memory=16384,
    timeout=4 * 3600,
)
def upload(repo: str, checkpoint: str) -> str:
    from huggingface_hub import HfApi  # noqa: PLC0415 - installed only in the remote image

    api = HfApi()
    api.create_repo(repo, repo_type="model", private=True, exist_ok=True)
    api.upload_folder(
        repo_id=repo,
        folder_path=checkpoint,
        ignore_patterns=SKIP,
        commit_message=f"Upload {Path(checkpoint).name}",
    )
    api.upload_file(path_or_fileobj=CARD, path_in_repo="README.md", repo_id=repo, commit_message="Model card")
    files = api.model_info(repo, files_metadata=True).siblings
    return "\n".join(f"{f.rfilename} {f.size}" for f in files)


@app.local_entrypoint()
def main(repo: str, checkpoint: str) -> None:
    print(upload.remote(repo=repo, checkpoint=checkpoint))  # noqa: T201
