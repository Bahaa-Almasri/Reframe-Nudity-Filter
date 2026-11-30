# Reframe nudity filter: code and run instructions (COE 547)

Reframe is a nudity filter built not to flag harmless skin. A CLIP ViT-L/14 teacher is distilled into a 4.3 MB MobileNetV3-Large TFLite model that runs on a phone.

## What's in this folder
| File | What it is |
|---|---|
| `reframe_nudity_filter.ipynb` | The full pipeline (Sections 1–14), saved with the outputs of the final Version C run. **These outputs are the source of the report's numbers.** Run it in Colab to reproduce them; Run all replaces the saved outputs. The students in this run were loaded from the training run below. |
| `reframe_nudity_filter.py` | The same code as plain Python, for reading and diffs. |
| `requirements.txt` | Environment and package versions. |
| `results/executed_runs/versionC_training_run.ipynb` | The Version C run in which both students were trained (training logs and times). It has the same numbers as the main notebook, without the UnsafeBench-only columns. |
| `results/executed_runs/versionB_run.ipynb` | The first run: Version B (text positives only, Gaussian noise, T2 teacher). It is the source of the Version B student and of the hard-negative-aware vs plain distillation ablation with a text teacher. It ran an earlier version of the notebook, and that code is saved in its own cells. **To reproduce these numbers, run `versionB_run.ipynb` itself.** Running the main notebook with `ALLOW_TRAINING_ON_UNSAFEBENCH = False` gives a newer Version B, which uses residual noise with re-centring and picks the teacher on validation, so its numbers differ. |
| `results/drive_outputs/` | Result tables, figures and models, copied from `MyDrive/reframe_nudity/outputs/` (see Outputs below). |

## Before the first run (5 minutes)
1. Accept UnsafeBench's terms on Hugging Face: https://huggingface.co/datasets/yiting/UnsafeBench
2. Create a Hugging Face **read** token: https://huggingface.co/settings/tokens
3. In Colab, open **File → Upload notebook** and choose `reframe_nudity_filter.ipynb`.
4. Click the **key icon** (Secrets) on the left. Add `HF_TOKEN` with your token and switch on "Notebook access". **Do this again for every newly uploaded copy of the notebook.** Access is per notebook. Without it, the secret request times out during Run all.
5. Choose **Runtime → Change runtime type → T4 GPU**.
6. `ALLOW_TRAINING_ON_UNSAFEBENCH = True` (Version C, trains on UnsafeBench images) is preset in the Settings cell. Set it to `False` for Version B (text positives only).
7. Choose **Runtime → Run all**. Approve the Google Drive prompt.

## What runs, and roughly how long it takes on a T4 (first run)
| Section | What | Time (estimate) |
|---|---|---|
| 3 | Download and unzip COCO train2017 (~18 GB) | 10–20 min |
| 4 | Download UnsafeBench and save its images locally | 5–10 min |
| 5–6 | CLIP embeddings (~40K images) + SD safety-checker baseline | 15–25 min |
| 7–10 | Modality-gap check, baselines, teacher heads, hard-negative mining | < 5 min |
| 11 | Student distillation (main + ablation) | 30–60 min |
| 12 | TFLite fp32/fp16/int8 + evaluation on CPU | 15–25 min |
| 13–14 | Grad-CAM, summary tables, ROC curves | < 5 min |

Slow results (embeddings, splits, models, tables, figures) are saved to `MyDrive/reframe_nudity/`. After a disconnect, choose **Run all** again: cached steps load in seconds. COCO and UnsafeBench images themselves must be downloaded again in a new session.

## Outputs (in `MyDrive/reframe_nudity/outputs/`)
`_B` = Version B (text positives only). `_C` = Version C (`ALLOW_TRAINING_ON_UNSAFEBENCH = True`). The two versions never overwrite each other.
- `results_main_B.csv`: sensitivity, specificity, Skin-Safe false-positive rate, ROC-AUC, PR-AUC, F1 and the blur band for every model. "ROC-AUC (UnsafeBench only)" ranks UnsafeBench nudity against UnsafeBench safe images only. It is the fair comparison for Version C, where every COCO training photo is a negative.
- `results_operating_points_B.csv`: the same models at 90% and 80% sensitivity (including UnsafeBench safe specificity at those points), and the sensitivity at a 1% or 5% false-alarm budget on everyday photos.
- `results_skin_safe_groups_B.csv`: false-positive rate per Skin-Safe group (hands, swimwear, eating, …).
- `compression_ladder_B.csv`: size, CPU latency and accuracy of teacher → fp32 → fp16 → INT8 (8-bit weights, float activations).
- `mined_hard_negatives.csv`, `latent_space_pca.png`, `gradcam_skinsafe.png`, `mined_examples.png`.
- `roc_curves_B.png`: two panels, all test images (left) and UnsafeBench only (right).
- `reframe_nudity_large_B_int8.tflite`: the phone model.
- `teacher_head_<name>.keras`: the chosen teacher. Section 10 picks it on validation data from T1, T2 and ZP (plus T3 and T-real for Version C).
- `student_large_hn_<B|C>_<teacher>_<noise>.keras`: the student. A new teacher means a new student. `student_large_hn.keras` is the first run's student (T2 teacher, Gaussian noise).

## Troubleshooting
- **"UnsafeBench did not load" (the run stops in Section 4)**: check that the token is in Secrets with Notebook access on, and that you accepted the dataset terms. If the secret can't be read, the login cell asks for the token in a hidden prompt. Run the login cell again, then choose **Runtime → Run cell and below** from the UnsafeBench cell. Without UnsafeBench, sensitivity can't be measured, so the run stops instead of producing numbers that can't be compared (`REQUIRE_UNSAFEBENCH = False` overrides this).
- **INT8 shows Spec 0.000 / FPR 1.000** (older notebook versions only): full-integer INT8 rounded every score to 0. The current notebook uses 8-bit weights with float activations.
- **"Could not detect UnsafeBench columns"**: the cell prints the real column names. Set `UB_IMAGE_COL`, `UB_LABEL_COL` and `UB_CATEGORY_COL` in Settings to match.
- **tf.data cache / lockfile error** after a crash: run `!rm -rf /content/work/tfcache_*` and rerun Section 11.
- **Out of GPU memory**: lower `BATCH_CLIP` to 64 or `BATCH_STUDENT` to 32.
- **Session time limit / disconnect**: embeddings and safety-checker scores are cached on Drive. Trained students are saved as `student_large_hn_<B|C>_<teacher>_<noise>.keras` and `student_large_plain_<B|C>_<teacher>_<noise>.keras`. With `REUSE_SAVED_STUDENTS = True`, a rerun loads them instead of retraining. Only the image downloads repeat.
- **No GPU available**: with Colab Pro, try another GPU type (L4, A100). On a CPU runtime the notebook still runs to the end, and with a Drive cache it skips the COCO photo download. It produces every baseline and teacher result, and skips the student, compression and Grad-CAM with a clear message.
- **"XNNPACK … failed" in Section 12 (fp16 or int8)**: handled automatically. The model runs on TFLite's built-in CPU kernels, shown in the "CPU kernels" column of the compression table.

## Credits: data, pretrained models and libraries
The notebook downloads all of these from their original sources. The saved notebooks contain no dataset photos: the photo figures (mined examples and Grad-CAM) were removed from their outputs because of the photos' licenses and the recognizable people in them. Rerunning the notebook makes them again. Each source's own license or terms apply.

COCO's annotations are CC BY 4.0. COCO does not own the photos: each keeps its own Flickr license. Of the 38,575 photos selected here, 69% are licensed for non-commercial use only and 32% do not allow derivatives (some are both).

| What | Used for | Source |
|---|---|---|
| COCO 2017 (train2017 images + captions) [Lin et al., ECCV 2014] | Everyday and Skin-Safe photos, caption text | https://cocodataset.org |
| UnsafeBench [Qu et al., ACM CCS 2025] | Nudity and safe test images; training images in Version C | https://huggingface.co/datasets/yiting/UnsafeBench (gated: accept its terms) |
| CLIP ViT-L/14 [Radford et al., ICML 2021] | Teacher image and text encoder | https://huggingface.co/openai/clip-vit-large-patch14 |
| Stable Diffusion safety checker (CompVis) | Baseline B2 | https://huggingface.co/CompVis/stable-diffusion-safety-checker |
| MobileNetV3-Large, ImageNet weights [Howard et al., ICCV 2019] | Student backbone | Keras Applications |
| TensorFlow / Keras, PyTorch, Hugging Face Transformers, Diffusers and Datasets, scikit-learn, LiteRT | Training, evaluation, TFLite conversion and inference | see `requirements.txt` |

## Ethics guard
The notebook never displays UnsafeBench images. The saved notebooks show no photos. A new run shows COCO photos only: the mined examples lightly blurred, the Grad-CAM photos not blurred. Faces can stay recognizable, and a few of these photos are captioned as nude, so check licenses and people's privacy before sharing them.
Nothing explicit is saved to Google Drive: only numeric embeddings, models and tables.
