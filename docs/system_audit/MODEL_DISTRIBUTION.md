# Model Registry and Distribution Status

The current registry is [`../../model_registry.json`](../../model_registry.json). It records model files, byte sizes, SHA-256 digests, and available checkpoint metadata. The five owner-trained required YOLO weights are recorded as authorized by the repository owner on 2026-12-20. M1 also includes the third-party NGIML CASIA2-EffNet localization checkpoint with its upstream attribution and Apache-2.0 license declaration. Upstream framework and training-data terms remain separately noted where applicable.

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

## Git LFS distribution status

Git LFS 3.8.1 is configured. The five owner-trained YOLO checkpoints were committed as LFS pointers and uploaded in commit `fd2f6e3`. The NGIML M1 checkpoint is an additional required LFS object; its LFS upload and clean-clone fetch must be verified for the commit that adds it. The required bundle is now approximately 324 MiB. Setup verifies size and SHA-256 for every required model and creates the M4 compatibility alias. Optional research checkpoints are intentionally not distributed and may be reported as missing without blocking setup.

For a new machine, install Git LFS and initialize it once, then clone normally:

```bash
git lfs install
git clone <repository-url>
```

The user-facing setup command also verifies registry integrity. If LFS smudge is skipped or a pointer is present instead of model bytes, setup fails closed. For offline transfer, an approved ZIP can contain registered filenames at its root and be installed with:

```bash
python scripts/setup_models.py --offline-bundle /path/to/insurai-models.zip
```

GitHub accepted the earlier five-model LFS upload and a fresh-clone download completed. The added M1 object still needs a remote push/fetch check. Long-term LFS availability and quota depend on the repository owner’s GitHub plan and continuing account access; verify quota before broad institutional distribution. No LFS history rewrite was done.

Prior clean-clone verification (before the NGIML addition): a shallow clone of `38cb239` fetched the five YOLO LFS payloads (about 219 MiB). That result does not verify the added M1 object. A fresh clone of the new model commit is required to close this gate.

On a first install, `python scripts/bootstrap.py` creates the isolated backend environment, installs the CPU PyTorch build by default, installs frontend packages, and runs diagnostics. On Linux or Windows with a supported NVIDIA driver, opt into CUDA with `python scripts/bootstrap.py --cuda`; subsequent launcher calls preserve that selected build. macOS uses standard PyTorch wheels. Apple MPS inference has not yet been verified for this project.

## M5 external model and license review

M5 uses the Hugging Face repository [`apple/DepthPro-hf`](https://huggingface.co/apple/DepthPro-hf), pinned in code and the registry to revision `de816c8ce7168afcb231f96d501d72b869d0beda`. The model is loaded through the Transformers cache; it is not present in the local offline ZIP registry. A GPU offline smoke test against the pinned, locally cached revision loaded successfully and returned an inference result. This confirms only the current machine's cached copy, not fresh-machine provisioning.

The model card identifies the Apple AMLR license. The [model license](https://huggingface.co/apple/DepthPro-hf/blob/main/LICENSE) must be reviewed by TIH-IoT/IIT Bombay for the intended insurance assessment use, redistribution, and institutional deployment. The registry therefore marks this asset `institutional_use_review_required` and `redistribution_authorized: false`; do not package or redistribute it until the institution confirms the applicable terms. If the intended use is outside those terms, replace it with a properly licensed model and revalidate M5 before release.

## YOLO model and project license findings

The five required YOLO checkpoints embed `AGPL-3.0` in their checkpoint metadata. The official [Ultralytics licensing page](https://www.ultralytics.com/license) says trained/fine-tuned YOLO models are covered by AGPL-3.0 by default and describes an Enterprise license route for uses that do not meet its AGPL conditions. This project has no root `LICENSE` file, and its Ultralytics-related training data sources do not yet have a complete, repository-backed redistribution record. The repo is public, but that alone does not establish the project's license or satisfy source/data obligations. TIH-IoT/IIT Bombay must determine the applicable project license and confirm that all model/data rights permit the intended handover. No legal conclusion is made here.

Checkpoint-specific evidence and gaps recorded in the registry:

- **M0 face detector:** checkpoint metadata records YOLO11n, a Kaggle working-directory dataset path, 225 epochs, and seed 42; the dataset identity/license and model owner are absent.
- **M0 plate detector:** metadata records YOLO11m and a temporary `/tmp/plate_yolo/data.yaml` path; source dataset and rights evidence are absent.
- **M2 classifier:** metadata records YOLO26n classification trained against `vehicle_classification_cls_v2`; dataset provenance and rights are not documented.
- **M3 segmentation:** archived training/run metadata record YOLO11l-seg v3 and the `m3_roboflow` prepared set. The training sources include multiple Roboflow exports and labeled-garage data; all source terms and fresh-clone availability still need review. Training scripts and datasets are excluded from production `main`; see `archive/pre-production-cleanup-2026-12-21`.
- **M4 interim checkpoint:** M4 reports identify this as a CarDD-derived checkpoint. The repository owner explicitly authorized submission of the project-trained weights, and this required checkpoint is already distributed through Git LFS. The repository still lacks the underlying written CarDD permission record; the checkpoint metadata also carries AGPL-3.0. The [official CarDD license](https://cardd-ustc.github.io/docs/CarDD_license.pdf) requires prior consent for research use, prior approval for commercial use, and prior authorization to distribute dataset contents. Record the owner attestation and have TIH-IoT/IIT Bombay review the applicable terms for institutional use. The current LFS delivery is not a legal determination of those terms.

The current repository has no root `LICENSE` file. This is a release blocker for deciding how the source and YOLO-derived weights are handed over. The official [Ultralytics license](https://www.ultralytics.com/license) describes AGPL-3.0 and Enterprise alternatives; the project owner and TIH-IoT/IIT Bombay should document the applicable route before the model payloads are published.

The Ultralytics checkpoint metadata also reports training versions, base checkpoint names, task/classes, and some training settings. These fields are recorded as observed artifacts, not independently verified provenance. Runtime version currently detected is Ultralytics 8.4.14; training versions differ by checkpoint.

## Model inventory caveats

- M0 face/plate files and M2/M3/M4 files are marked required based on active loader paths; runtime behavior may degrade or return unavailable if they are absent.
- M1 includes the NGIML CASIA2-EffNet-42 image-manipulation localization checkpoint in Git LFS. It is an advisory research model trained on CASIA v2, not a vehicle-claim validated fraud model. The original owner-trained M1 EfficientNet-B4 artifact remains absent.
- M5 obtains its depth model through the Hugging Face Transformers cache, outside the local checkpoint ZIP. The model ID and revision are pinned; institutionally approved provisioning and license review remain unresolved.
- Diagnostics reports local registry readiness separately from the M5 Hugging Face cache. A local registry status of `local_ready` does not mean M5 weights are installed or that a first run can work offline.
- The M4 `m4_interim_demo_yolo11x_seg.pt` path is a local symlink to `cardd_yolo11x_seg.pt`; setup materializes that runtime name.
- Model metadata and metric reports are not independently re-evaluated by the registry.
