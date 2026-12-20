# Model Registry and Distribution Status

The current registry is [`../../model_registry.json`](../../model_registry.json). It records 12 model files found in the working tree, their byte sizes and SHA-256 digests. The entries are an inventory, not a statement that the weights are approved for redistribution. Provenance, license, ownership, and redistribution authorization are unresolved for every listed asset.

## Verify installed files

From the repository root:

```bash
python scripts/setup_models.py --audit-only
```

The check reports missing files, size mismatches, and checksum mismatches. It does not initialize frameworks or prove that a checkpoint can be loaded.

Run system diagnostics with:

```bash
python scripts/diagnose.py
```

Add `--check-health` to probe `http://127.0.0.1:8000/health`. The command reports platform/runtime versions, available commands, installed ML packages, registry integrity, and health reachability. It does not install anything or print environment variable values.

## Offline installation

An institutionally approved ZIP can contain registered checkpoint filenames at the ZIP root. Install it with:

```bash
python scripts/setup_models.py --offline-bundle /path/to/insurai-models.zip
```

The installer verifies each required file before atomically placing it in `backend/models/`. It creates the M4 interim alias from the canonical CarDD checkpoint using a hard link where available, with a copy fallback.

## Git LFS option for institutionally approved weights

The repository now marks model-weight formats in [`.gitattributes`](../../.gitattributes) for Git LFS. The five required local checkpoints are explicitly unignored in `.gitignore`, so an authorized maintainer can add them after installing and initializing Git LFS:

```bash
git lfs install
git add .gitattributes .gitignore
git add backend/models/yolo11n_face.pt backend/models/yolo11m_plates.pt
git add backend/models/yolo26n_finetuned.pt backend/models/yolo11l_parts_combined_v3.pt
git add backend/models/cardd_yolo11x_seg.pt
git lfs ls-files
```

Before pushing, confirm with the GitHub repository owner that LFS is enabled and the owner has enough storage and monthly download bandwidth. These five required local checkpoints total approximately 230 MB; each fresh clone that downloads them consumes approximately that much LFS bandwidth. GitHub's included quota varies by account plan. [GitHub LFS billing and quotas](https://docs.github.com/en/billing/concepts/product-billing/git-lfs). The LFS client is a separate installation on Windows, macOS, and Linux; see [GitHub's installation instructions](https://docs.github.com/en/repositories/working-with-files/managing-large-files/installing-git-large-file-storage).

When approved model files have been committed and pushed as LFS objects, a machine with Git LFS installed and initialized can fetch the payloads during a normal clone:

```bash
git lfs install   # one-time per user/system
git clone <institutional-repository-url>
```

The install command is a prerequisite; bare Git does not fetch LFS payloads by itself. A clone performed without a working LFS client may contain pointer text in place of the weights. The project bootstrap still validates model hashes and will stop if only pointers are present.

**Do not push weights until provenance, licenses, and redistribution authorization are confirmed.** Existing history is not migrated by `.gitattributes`; the current `.git` pack is about 2.6 GiB, and `git lfs migrate import` would rewrite commit history. No history rewrite is authorized. Git LFS 3.8.1 is installed and initialized on the current Linux checkout, and pointer conversion was verified in a disposable repository. No project model payloads have been staged or pushed. The authenticated GitHub account has repository push permission, but LFS storage/bandwidth quota and upload/download behavior remain unverified. Once approved models are added, their new Git blobs become LFS pointers without rewriting prior commits.

## Online installation status

Run `python scripts/setup_models.py` to check/install models. The current manifest deliberately has no download URLs, so a fresh machine reports that required models lack an authorized durable source. Do not insert a personal Drive, Kaggle, or cloud credential. Before enabling automatic downloads, the repository owner/institution must approve durable institution-controlled URLs and confirm the licenses and terms permit distribution. Then record the URL and rights evidence in the registry and test from a clean environment.

Downloads currently use a temporary `.part` file and validate the final SHA-256 before promotion. Resume support is not implemented. Offline and online installation do not yet test framework compatibility or model inference.

## M5 external model and license review

M5 uses the Hugging Face repository [`apple/DepthPro-hf`](https://huggingface.co/apple/DepthPro-hf), pinned in code and the registry to revision `de816c8ce7168afcb231f96d501d72b869d0beda`. The model is loaded through the Transformers cache; it is not present in the local offline ZIP registry. A GPU offline smoke test against the pinned, locally cached revision loaded successfully and returned an inference result. This confirms only the current machine's cached copy, not fresh-machine provisioning.

The model card identifies the Apple AMLR license. The [model license](https://huggingface.co/apple/DepthPro-hf/blob/main/LICENSE) must be reviewed by TIH-IoT/IIT Bombay for the intended insurance assessment use, redistribution, and institutional deployment. The registry therefore marks this asset `institutional_use_review_required` and `redistribution_authorized: false`; do not package or redistribute it until the institution confirms the applicable terms. If the intended use is outside those terms, replace it with a properly licensed model and revalidate M5 before release.

## Model inventory caveats

- M0 face/plate files and M2/M3/M4 files are marked required based on active loader paths; runtime behavior may degrade or return unavailable if they are absent.
- M1 EfficientNet and alternate M3/M4 checkpoints are registered as optional candidates. Their presence in the tree does not make them production-approved.
- M5 obtains its depth model through the Hugging Face Transformers cache, outside the local checkpoint ZIP. The model ID and revision are pinned; institutionally approved provisioning and license review remain unresolved.
- Diagnostics reports local registry readiness separately from the M5 Hugging Face cache. A local registry status of `local_ready` does not mean M5 weights are installed or that a first run can work offline.
- The M4 `m4_interim_demo_yolo11x_seg.pt` path is a local symlink to `cardd_yolo11x_seg.pt`; setup materializes that runtime name.
- Model metadata and metric reports are not independently re-evaluated by the registry.
