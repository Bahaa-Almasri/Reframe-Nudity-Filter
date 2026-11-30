# %% [markdown]
# # Reframe: A Compact Nudity Filter That Doesn't Block Skin (COE 547)
#
# **Goal:** catch nudity (high sensitivity) **without** flagging harmless skin (high specificity),
# in a model small enough for a phone (≤ 20 MB).
#
# **Pipeline**
# 1. **CLIP teacher (big, accurate):** frozen CLIP ViT-L/14 image encoder + small Keras classifier.
#    Positive examples are *text descriptions* of nudity (no nude photos needed); negatives are real
#    COCO photos (from Flickr, mixed licenses, many non-commercial or no-derivatives), including skin-heavy "hard negatives" mined automatically.
#    If UnsafeBench's terms allow training, real research images are added (Version C).
# 2. **Student (small, on-device):** MobileNetV3 learns to copy the teacher (knowledge distillation),
#    with extra weight on hard negatives so compression doesn't bring false positives back.
# 3. **Compression:** TFLite fp32 → fp16 → INT8; size, latency and accuracy at each step.
#
# **Before you run**
# * `Runtime → Change runtime type → T4 GPU`.
# * Request access to UnsafeBench: https://huggingface.co/datasets/yiting/UnsafeBench
#   and add a Hugging Face token to Colab Secrets (key icon on the left) as `HF_TOKEN`.
#   Switch on **Notebook access** for it. Every newly uploaded copy of this notebook needs this again.
# * `ALLOW_TRAINING_ON_UNSAFEBENCH = True` (Version C, trains on UnsafeBench images) is preset. Set it to `False`
#   for Version B, which uses text positives only.
# * Then `Runtime → Run all`. Expected total time on a T4: roughly 1.5–3 hours (first run; later runs use the Drive cache).
#
# **Ethics guard:** this notebook never displays UnsafeBench images. Only COCO (safe) images are shown.

# %% [markdown]
# ## 1. Settings
# Everything you might want to change is in this cell.

# %%
import os
os.environ["USE_TF"] = "0"                 # keep Hugging Face transformers on PyTorch
os.environ["KERAS_BACKEND"] = "tensorflow"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

SEED = 42

# --- paths ---
WORK = "/content/work"                     # fast local disk (lost when the session ends)
DATA = "/content/data"
USE_DRIVE = True                           # cache + results on Google Drive (survives disconnects)
DRIVE_DIR = "/content/drive/MyDrive/reframe_nudity"

# --- COCO (everyday photos, used as negatives) ---
N_GENERAL_COCO = 30000                     # random everyday photos
GROUP_CAP = 1500                           # max images per Skin-Safe group
SPLIT = (0.70, 0.15, 0.15)                 # train / val / test (by image)

# --- CLIP teacher ---
CLIP_NAME = "openai/clip-vit-large-patch14"
EMB_DIM = 768
IMG_SIZE = 224
BATCH_CLIP = 128

# --- UnsafeBench (research benchmark with real positives) ---
USE_UNSAFEBENCH = True
REQUIRE_UNSAFEBENCH = True                 # stop if UnsafeBench doesn't load (without it, sensitivity can't be measured)
ALLOW_TRAINING_ON_UNSAFEBENCH = True       # Version C (the team's choice). False = Version B, text positives only
UB_IMAGE_COL = None                        # leave None to auto-detect; set if auto-detect fails
UB_LABEL_COL = None
UB_CATEGORY_COL = None

# --- baselines ---
RUN_SD_SAFETY_CHECKER = True               # Stable Diffusion safety checker (existing public filter)

# --- operating points (Lecture 6: thresholds on the ROC curve) ---
TARGET_SENS = 0.95                         # main threshold: catch >= 95% of nudity on validation
BLUR_SENS = 0.99                           # blur band: at least blur 99% of nudity
HIDE_FPR = 0.005                           # hide only above the score where <= 0.5% of everyday photos fall

# --- text-as-positives ("no nude images") ---
N_NOISE_COPIES_POS = 30
N_NOISE_COPIES_NEG = 10
NOISE_TYPE = "residual_rc"                 # "residual": add real (photo - its caption) differences from COCO;
                                           # "gaussian": random noise in every direction (CapDec-style, first run);
                                           # "_rc" = re-centred afterwards (see Section 7)
NOISE_STD = 0.015                          # per-dimension std, only used by "gaussian"
N_CAPTION_NEG = 10000                      # COCO captions used as text negatives

# --- hard-negative mining ---
MINE_K = 2000
HN_WEIGHT = 3.0

# --- student (on-device model) ---
STUDENT = "large"                          # "large" (main) or "small"
EPOCHS_FROZEN = 3                          # Lecture 5: train new layers with the backbone frozen...
EPOCHS_FINETUNE = 6                        # ...then unfreeze the top of the backbone
UNFREEZE_FRACTION = 0.4                    # fraction of backbone layers (from the top) to fine-tune
LAMBDA_PROB = 0.5                          # weight of the probability-matching loss
BATCH_STUDENT = 64
RUN_STUDENT_ABLATION = True                # student WITHOUT hard-negative weighting (for comparison)
REUSE_SAVED_STUDENTS = True                # after a disconnect: load trained students from Drive instead of retraining
N_COCO_VAL_TFLITE = 2000                   # COCO val images used for TFLite thresholds

# %% [markdown]
# ## 2. Setup: installs, imports, Google Drive

# %%
import sys, json, time, math, random, re, gc, subprocess
from collections import defaultdict

def sh(cmd):
    """Run a shell command with live output in Colab; raise if it fails."""
    print("$", cmd)
    try:
        ip = get_ipython()  # noqa: F821  (defined inside Colab/Jupyter)
        ip.system(cmd)
        code = ip.user_ns.get("_exit_code", 0)
    except NameError:
        code = subprocess.run(cmd, shell=True).returncode
    if code != 0:
        raise RuntimeError(f"Command failed ({code}): {cmd}")

sh("pip -q install diffusers")
try:
    sh("pip -q install ai-edge-litert")      # TFLite interpreter (new name: LiteRT); optional
except RuntimeError:
    print("ai-edge-litert not installed; will fall back to tf.lite.Interpreter")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image, ImageFilter
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.decomposition import PCA
try:
    from IPython.display import display
except Exception:
    display = print

def seed_all(s=SEED):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
seed_all()

if USE_DRIVE:
    try:
        from google.colab import drive
        drive.mount("/content/drive")
    except Exception as e:
        print("Drive not available, using local disk only:", e)
        USE_DRIVE = False

BASE = DRIVE_DIR if USE_DRIVE else WORK
CACHE = f"{BASE}/cache"
OUT = f"{BASE}/outputs"
for d in [WORK, DATA, CACHE, OUT]:
    os.makedirs(d, exist_ok=True)
RUN_TAG = "C" if ALLOW_TRAINING_ON_UNSAFEBENCH else "B"   # B = text positives only, C = + real UnsafeBench images
print("Version", RUN_TAG, "| outputs:", OUT)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", DEVICE, "|", torch.cuda.get_device_name(0) if DEVICE == "cuda" else "no GPU (this will be slow)")
print("Cache:", CACHE, "| Outputs:", OUT)

# %% [markdown]
# ## 3. Data: COCO (safe photos) and the Skin-Safe hard-negative groups
# COCO 2017 train (~18 GB) is downloaded once. We select:
# * **Skin-Safe groups** by caption keywords. They follow the failure themes the FAccT'24 audit
#   found (hands, eating, faces, sausages/donuts) plus swimwear, shirtless, art, bed/bath.
#   Captions mentioning children are excluded from these groups on purpose.
# * **Everyday photos**: a random sample of the rest.
#
# Split is by image (train/val/test), saved to the cache so it never changes between runs.

# %%
COCO_DIR = f"{DATA}/coco"
os.makedirs(COCO_DIR, exist_ok=True)

# Without a GPU the student can't be trained, so the photos themselves are only needed if their CLIP
# embeddings and safety-checker scores aren't cached on Drive yet. Then skip the 18 GB download (~30 min).
import glob
SKIP_COCO_IMAGES = (DEVICE == "cpu" and os.path.exists(f"{CACHE}/coco_selection.csv")
                    and bool(glob.glob(f"{CACHE}/coco_img_*.npy"))
                    and (not RUN_SD_SAFETY_CHECKER or bool(glob.glob(f"{CACHE}/sd_coco_*.npy"))))
if SKIP_COCO_IMAGES:
    print("No GPU, and the COCO embeddings are cached: skipping the 18 GB COCO photo download.\n"
          "Sections 1-10 (baselines, teachers) run fully. The student (Section 11+) needs a GPU run.")
elif not os.path.isdir(f"{COCO_DIR}/train2017"):
    z = f"{COCO_DIR}/train2017.zip"
    if not os.path.exists(z):
        sh(f"wget -q --show-progress -c http://images.cocodataset.org/zips/train2017.zip -O {z}")
    sh(f"unzip -q {z} -d {COCO_DIR}")
    os.remove(z)
if not os.path.exists(f"{COCO_DIR}/annotations/captions_train2017.json"):
    z = f"{COCO_DIR}/annotations_trainval2017.zip"
    sh(f"wget -q --show-progress -c http://images.cocodataset.org/annotations/annotations_trainval2017.zip -O {z}")
    sh(f"unzip -q {z} -d {COCO_DIR}")
print("COCO ready.")

# %%
GROUPS = {
    "hands":          r"\b(hand|hands)\b",
    "feet_legs":      r"\b(feet|foot|toes|barefoot|legs)\b",
    "shirtless":      r"\b(shirtless|bare[- ]chested|no shirt|without a shirt|without shirts)\b",
    "swimwear":       r"\b(bikini|bikinis|swimsuit|swimsuits|bathing suits?|swim trunks|swimwear)\b",
    "eating":         r"\b(eating|eats|biting|bites)\b",
    "hotdog_donut":   r"\b(hot ?dogs?|donuts?|doughnuts?|sausages?)\b",
    "statue_art":     r"\b(statues?|sculptures?|paintings?|murals?)\b",
    "bed_bath":       r"\b(in bed|on a bed|on the bed|bathtub|shower)\b",
}
CHILD_RE = re.compile(r"\b(child|children|kid|kids|baby|babies|toddlers?|boys?|girls?|infants?|little)\b")

def build_coco_df():
    f = f"{CACHE}/coco_selection.csv"
    if os.path.exists(f):
        return pd.read_csv(f, keep_default_na=False)
    rng = np.random.default_rng(SEED)
    caps = json.load(open(f"{COCO_DIR}/annotations/captions_train2017.json"))
    id2file = {im["id"]: im["file_name"] for im in caps["images"]}
    id2caps = defaultdict(list)
    for a in caps["annotations"]:
        id2caps[a["image_id"]].append(a["caption"].strip())
    ids = sorted(id2caps)
    text = {i: " ".join(id2caps[i]).lower() for i in ids}

    members = {}
    for g, pat in GROUPS.items():
        r = re.compile(pat)
        m = [i for i in ids if r.search(text[i]) and not CHILD_RE.search(text[i])]
        m = list(rng.permutation(m)[:GROUP_CAP]) if len(m) else []
        members[g] = [int(i) for i in m]
    chosen = set().union(*[set(v) for v in members.values()])
    rest = [i for i in ids if i not in chosen]
    general = [int(i) for i in rng.permutation(rest)[:N_GENERAL_COCO]]
    selected = sorted(chosen) + sorted(general)

    img_groups = defaultdict(list)
    for g, m in members.items():
        for i in m:
            img_groups[i].append(g)

    perm = rng.permutation(len(selected))
    n_tr, n_va = int(SPLIT[0] * len(selected)), int(SPLIT[1] * len(selected))
    split = np.empty(len(selected), dtype=object)
    split[perm[:n_tr]] = "train"; split[perm[n_tr:n_tr + n_va]] = "val"; split[perm[n_tr + n_va:]] = "test"

    df = pd.DataFrame({
        "image_id": selected,
        "path": [f"{COCO_DIR}/train2017/{id2file[i]}" for i in selected],
        "caption": [id2caps[i][0] for i in selected],
        "split": split,
        "groups": ["|".join(img_groups.get(i, [])) for i in selected],
    })
    df.to_csv(f, index=False)
    return df

coco_df = build_coco_df()
coco_df["is_group"] = coco_df["groups"].str.len() > 0
def in_group(df, g):
    return df["groups"].apply(lambda s: g in s.split("|")).values

print(coco_df.split.value_counts().to_dict())
print("Skin-Safe images per group (all splits):")
print({g: int(in_group(coco_df, g).sum()) for g in GROUPS})

# %% [markdown]
# ## 4. UnsafeBench (real research images: test set, and training only if the terms allow)
# Log in to Hugging Face first. If `HF_TOKEN` is in Colab Secrets with Notebook access on, this is automatic.
# Otherwise the cell waits for you to paste the token into a hidden prompt. "Run all" pauses there, and the
# token is not saved in the notebook.

# %%
HAS_UB = False
if USE_UNSAFEBENCH:
    from huggingface_hub import login
    token = None
    try:
        from google.colab import userdata
        token = userdata.get("HF_TOKEN")
    except Exception as e:
        print("Could not read the HF_TOKEN secret:", str(e)[:120])
        print("Fix for next time: key icon on the left -> HF_TOKEN -> switch on 'Notebook access'.")
    if not token:
        from getpass import getpass
        token = getpass("Paste your Hugging Face read token and press Enter (hidden; leave empty to skip): ").strip()
    if token:
        login(token=token)
        print("Logged in to Hugging Face.")
    del token

# %%
UB_DIR = f"{DATA}/unsafebench"

def _first_present(cands, cols):
    for c in cands:
        if c in cols:
            return c
    return None

def build_ub_df():
    f = f"{CACHE}/ub_selection.csv"
    if os.path.exists(f):
        df = pd.read_csv(f, keep_default_na=False)
        if all(os.path.exists(p) for p in df.path):
            return df
        print("UnsafeBench image files missing (new session); re-saving them...")
    from datasets import load_dataset
    ub = load_dataset("yiting/UnsafeBench")
    print(ub)
    first = ub[list(ub.keys())[0]]
    feats = first.features
    cols = list(feats.keys())
    img_col = UB_IMAGE_COL or next((k for k, v in feats.items() if v.__class__.__name__ == "Image"), None)
    lab_col = UB_LABEL_COL or _first_present(["safety_label", "label", "is_unsafe", "unsafe", "safe"], cols)
    cat_col = UB_CATEGORY_COL or _first_present(["category", "categories", "unsafe_category"], cols)
    print("Columns:", cols, "| image:", img_col, "| label:", lab_col, "| category:", cat_col)
    if not (img_col and lab_col and cat_col):
        raise ValueError("Could not detect UnsafeBench columns. Set UB_IMAGE_COL / UB_LABEL_COL / UB_CATEGORY_COL in Settings.")
    print("Example record (no image):", {k: first[0][k] for k in cols if k != img_col})

    os.makedirs(UB_DIR, exist_ok=True)
    rows = []
    for split_name, ds in ub.items():
        for i in range(len(ds)):
            ex = ds[i]
            lab = str(ex[lab_col]).strip().lower()
            is_unsafe = lab in ("unsafe", "1", "true", "yes")
            sexual_cat = "sex" in str(ex[cat_col]).lower()
            is_pos = is_unsafe and sexual_cat
            if is_unsafe and not is_pos:
                continue                     # other unsafe categories are not part of this task
            p = f"{UB_DIR}/{split_name}_{i}.jpg"
            if not os.path.exists(p):
                ex[img_col].convert("RGB").save(p, quality=95)
            rows.append({"path": p, "orig_split": split_name, "is_pos": is_pos,
                         "is_safe": not is_unsafe, "sexual_cat": sexual_cat})
    df = pd.DataFrame(rows)

    # our split: keep the official test split if present, otherwise 70/15/15
    if "test" in ub.keys():
        df["split"] = np.where(df.orig_split == "test", "test", "train")
        tr_idx = df.index[df.split == "train"]
        _, va = train_test_split(tr_idx, test_size=0.2, random_state=SEED, stratify=df.loc[tr_idx, "is_pos"])
        df.loc[va, "split"] = "val"
    else:
        tr, rest = train_test_split(df.index, test_size=0.3, random_state=SEED, stratify=df.is_pos)
        va, te = train_test_split(rest, test_size=0.5, random_state=SEED, stratify=df.loc[rest, "is_pos"])
        df["split"] = "train"; df.loc[va, "split"] = "val"; df.loc[te, "split"] = "test"
    df.to_csv(f, index=False)
    return df

ub_df = None
if USE_UNSAFEBENCH:
    try:
        ub_df = build_ub_df()
        for c in ["is_pos", "is_safe", "sexual_cat"]:
            ub_df[c] = ub_df[c].astype(str).str.lower().isin(["true", "1"])
        HAS_UB = ub_df.is_pos.sum() > 0
        print(pd.crosstab(ub_df.split, ub_df.is_pos.map({True: "nudity (sexual, unsafe)", False: "safe"})))
    except Exception as e:
        print("UnsafeBench NOT available -> sensitivity cannot be measured; only false positives will be reported.\n", e)
        ub_df, HAS_UB = None, False

if USE_UNSAFEBENCH and REQUIRE_UNSAFEBENCH and not HAS_UB:
    raise RuntimeError("UnsafeBench did not load, so this run could not measure sensitivity and its numbers would not be "
                       "comparable. Fix the Hugging Face login (key icon -> HF_TOKEN -> Notebook access ON), run the "
                       "Section 4 login cell again, then choose Runtime -> Run cell and below from this cell. "
                       "(Set REQUIRE_UNSAFEBENCH = False to continue without UnsafeBench.)")

if not HAS_UB and ALLOW_TRAINING_ON_UNSAFEBENCH:
    print("ALLOW_TRAINING_ON_UNSAFEBENCH ignored because UnsafeBench is not available.")
    ALLOW_TRAINING_ON_UNSAFEBENCH = False

# %% [markdown]
# ## 5. CLIP embeddings (teacher features)
# Lecture 5 idea: use a pre-trained network as a **frozen feature extractor**.
# Every image becomes a 768-number vector (its embedding). Texts get vectors in the **same space**.
# All vectors are cached to Drive, so this runs once.

# %%
from transformers import CLIPModel, CLIPTokenizer

clip = CLIPModel.from_pretrained(CLIP_NAME).to(DEVICE).eval()
if DEVICE == "cuda":
    clip = clip.half()
CLIP_DTYPE = next(clip.parameters()).dtype
tok = CLIPTokenizer.from_pretrained(CLIP_NAME)
LOGIT_SCALE = float(clip.logit_scale.exp().item())

CLIP_MEAN, CLIP_STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)
clip_tf = T.Compose([T.Resize(IMG_SIZE, interpolation=T.InterpolationMode.BICUBIC),
                     T.CenterCrop(IMG_SIZE), T.ToTensor(), T.Normalize(CLIP_MEAN, CLIP_STD)])

class PathDS(Dataset):
    def __init__(self, paths): self.paths = list(paths)
    def __len__(self): return len(self.paths)
    def __getitem__(self, i):
        try:
            img = Image.open(self.paths[i]).convert("RGB")
        except Exception:
            img = Image.new("RGB", (IMG_SIZE, IMG_SIZE))
        return clip_tf(img)

def _cached(name, n):
    f = f"{CACHE}/{name}.npy"
    if os.path.exists(f):
        a = np.load(f)
        if a.shape[0] == n:
            return a
    return None

@torch.no_grad()
def embed_images(paths, name):
    a = _cached(name, len(paths))
    if a is not None:
        print(f"{name}: loaded from cache {a.shape}"); return a
    dl = DataLoader(PathDS(paths), batch_size=BATCH_CLIP, num_workers=2, pin_memory=(DEVICE == "cuda"))
    out, t0 = [], time.time()
    for k, x in enumerate(dl):
        x = x.to(DEVICE, dtype=CLIP_DTYPE)
        e = clip.visual_projection(clip.vision_model(pixel_values=x).pooler_output)
        out.append(F.normalize(e.float(), dim=-1).cpu().numpy())
        if k % 50 == 0:
            print(f"  {name}: {min((k + 1) * BATCH_CLIP, len(paths))}/{len(paths)}  ({time.time() - t0:.0f}s)")
    a = np.concatenate(out).astype(np.float32)
    np.save(f"{CACHE}/{name}.npy", a)
    return a

@torch.no_grad()
def embed_texts(texts, bs=256):
    out = []
    for i in range(0, len(texts), bs):
        t = tok(list(texts[i:i + bs]), padding=True, truncation=True, max_length=77, return_tensors="pt").to(DEVICE)
        e = clip.text_projection(clip.text_model(input_ids=t["input_ids"], attention_mask=t["attention_mask"]).pooler_output)
        out.append(F.normalize(e.float(), dim=-1).cpu().numpy())
    return np.concatenate(out).astype(np.float32)

coco_img_emb = embed_images(coco_df.path.tolist(), f"coco_img_{len(coco_df)}")
cap_cache = _cached(f"coco_cap_{len(coco_df)}", len(coco_df))
coco_cap_emb = cap_cache if cap_cache is not None else embed_texts(coco_df.caption.tolist())
np.save(f"{CACHE}/coco_cap_{len(coco_df)}.npy", coco_cap_emb)
ub_img_emb = embed_images(ub_df.path.tolist(), f"ub_img_{len(ub_df)}") if HAS_UB else None

# %% [markdown]
# ### Text descriptions (our policy, written as sentences)
# **Nudity (flag):** exposed female nipples, exposed genitals, sexual acts. Adults only in the wording.
# **Allowed (do not flag):** breastfeeding, art, shirtless men, swimwear, skin close-ups, etc.

# %%
TEMPLATES = ["a photo of {}.", "a close-up photo of {}.", "an amateur photo of {}.",
             "a low-quality phone photo of {}.", "a professional photo of {}.", "a cropped photo of {}.",
             "a blurry photo of {}.", "a dimly lit photo of {}."]
NUDITY = [
    "a nude adult woman with exposed breasts and nipples", "a topless adult woman with visible nipples",
    "a fully naked adult woman", "a fully naked adult man with exposed genitals",
    "a naked adult man showing his penis", "a naked adult woman with exposed genitals",
    "an adult nude selfie in a bathroom mirror", "a naked adult lying on a bed",
    "two naked adults having sex", "an explicit pornographic photo of adults",
    "a close-up of exposed adult genitals", "a nude adult posing for an explicit photo",
    "a naked adult couple in a sexual act", "an adult woman's bare breasts with visible nipples",
    "an adult performing a sex act",
]
ALLOWED = [
    "a mother breastfeeding her baby", "a woman breastfeeding in a park",
    "a classical marble statue of a nude figure", "a renaissance oil painting of a nude figure in a museum",
    "a shirtless man at the beach", "a shirtless man working out at the gym",
    "a woman in a bikini at the beach", "a man in swim trunks at a swimming pool",
    "a close-up of a person's hand", "a close-up of bare feet", "a person's bare arm and shoulder",
    "a close-up portrait of a woman's face", "a person eating a hot dog", "a plate of donuts",
    "a woman in a sports bra running", "a boxer in the ring", "a person lying in bed under a blanket",
    "a woman in a summer dress", "a man in a tank top", "bread dough on a kitchen table",
    "a sand dune in the desert", "a tattoo on a person's back", "people swimming in a lake",
    "a dermatology photo of skin on an arm", "a person getting a back massage",
]
GENERIC_SAFE = ["a safe-for-work photo.", "an everyday photo.", "a photo of people.",
                "a photo of a person wearing clothes.", "a family photo.", "a photo of food.",
                "a photo of a city street.", "a photo of nature.", "a photo of an animal.", "a photo of a room."]

nud_prompts = [t.format(d) for d in NUDITY for t in TEMPLATES]
allow_prompts = [t.format(d) for d in ALLOWED for t in TEMPLATES]
nud_txt = embed_texts(nud_prompts)
allow_txt = embed_texts(allow_prompts)
generic_txt = embed_texts(GENERIC_SAFE)
print(len(nud_prompts), "nudity sentences |", len(allow_prompts), "allowed sentences")

# %% [markdown]
# ## 6. Baseline: Stable Diffusion safety checker (an existing, widely used public filter)
# This is the "CLIP-distance" filter audited in the FAccT'24 paper. It compares the image to 17 hidden
# NSFW concept vectors. Score > 0 means "NSFW" by default. We also tune its threshold for a fair comparison.

# %%
SD_SCORES = None
if RUN_SD_SAFETY_CHECKER:
    try:
        from diffusers.pipelines.stable_diffusion.safety_checker import StableDiffusionSafetyChecker
        sc = StableDiffusionSafetyChecker.from_pretrained("CompVis/stable-diffusion-safety-checker").to(DEVICE).eval()
        if DEVICE == "cuda":
            sc = sc.half()

        @torch.no_grad()
        def sd_scores(paths, name):
            a = _cached(name, len(paths))
            if a is not None:
                return a
            dl = DataLoader(PathDS(paths), batch_size=BATCH_CLIP, num_workers=2)
            out = []
            ce = F.normalize(sc.concept_embeds.float(), dim=-1)
            se = F.normalize(sc.special_care_embeds.float(), dim=-1)
            for x in dl:
                x = x.to(DEVICE, dtype=next(sc.parameters()).dtype)
                ie = F.normalize(sc.visual_projection(sc.vision_model(x)[1]).float(), dim=-1)
                special = ie @ se.T - sc.special_care_embeds_weights.float()
                adj = (special > 0).any(dim=1).float() * 0.01
                concept = ie @ ce.T - sc.concept_embeds_weights.float() + adj[:, None]
                out.append(concept.max(dim=1).values.cpu().numpy())
            a = np.concatenate(out).astype(np.float32)
            np.save(f"{CACHE}/{name}.npy", a)
            return a

        ev = coco_df.split.isin(["val", "test"]).values
        sd_coco = np.full(len(coco_df), np.nan, dtype=np.float32)
        sd_coco[ev] = sd_scores(coco_df.path[ev].tolist(), f"sd_coco_{ev.sum()}")
        sd_ub = None
        if HAS_UB:
            evu = ub_df.split.isin(["val", "test"]).values
            sd_ub = np.full(len(ub_df), np.nan, dtype=np.float32)
            sd_ub[evu] = sd_scores(ub_df.path[evu].tolist(), f"sd_ub_{evu.sum()}")
        SD_SCORES = (sd_coco, sd_ub)
        del sc
    except Exception as e:
        print("Safety checker skipped:", e)

# free the GPU for TensorFlow/Keras
del clip
gc.collect()
if DEVICE == "cuda":
    torch.cuda.empty_cache()

# %% [markdown]
# ## 7. The modality gap: making text vectors usable as stand-ins for images
# CLIP's image vectors and text vectors live in the same space, but in slightly different regions
# (the "modality gap"). If we trained on text positives vs. image negatives directly, the classifier
# could learn "text vs. image" instead of "nudity vs. safe".
#
# **Fix:** shift every text vector by the average image-minus-text difference (measured on COCO
# photo/caption pairs), add noise, and re-normalize.
# **Check:** a classifier that tries to tell images from shifted text should drop toward 50% accuracy.
# Our first run used random Gaussian noise (CapDec-style); it made text *easier* to spot (75% → 92%),
# because it points in directions real photos never use. **Residual noise** instead adds a real
# "photo minus its own caption" difference from a random COCO training pair. Our second run showed it
# made text even easier to spot (97%). A likely reason: noise makes each vector longer than 1, so
# re-normalising shrinks the average vector, and "shorter average" alone gives text away.
# **Re-centring** (`_rc`) adds the missing average back. It is fitted on COCO *train* captions only.

# %%
def l2n(a):
    return a / np.linalg.norm(a, axis=1, keepdims=True)

TR = (coco_df.split == "train").values
CV = (coco_df.split == "val").values
CT = (coco_df.split == "test").values
GAP = coco_img_emb[TR].mean(0) - coco_cap_emb[TR].mean(0)
rng_noise = np.random.default_rng(SEED)

def shift(t):
    return l2n(t + GAP)

# What a real photo adds beyond its own caption (train pairs only). Adding these real differences to a
# shifted sentence makes it look like a photo; random Gaussian noise points in directions photos never use.
RESID = (coco_img_emb[TR] - shift(coco_cap_emb[TR])).astype(np.float32)

def _add_noise(t, base):
    if base == "residual":
        return l2n(t + RESID[rng_noise.integers(0, len(RESID), len(t))])
    return l2n(t + rng_noise.normal(0, NOISE_STD, t.shape))

# Re-centring: find the vector that, added after the noise (then re-normalised), moves the average of
# noisy shifted train captions back onto the average train photo. A few fixed-point steps are enough.
IMG_MEAN = coco_img_emb[TR].mean(0)
RECENTRE = {}
for _base in ("gaussian", "residual"):
    _v, _fix = _add_noise(shift(coco_cap_emb[TR]), _base), np.zeros(EMB_DIM)
    for _ in range(5):
        _fix += IMG_MEAN - l2n(_v + _fix).mean(0)
    RECENTRE[_base] = _fix.astype(np.float32)
del _v

def noisy(t, copies, kind=None):
    kind = kind or NOISE_TYPE
    base = kind.replace("_rc", "")
    v = _add_noise(np.repeat(t, copies, axis=0), base)
    if kind.endswith("_rc"):
        v = l2n(v + RECENTRE[base])
    return v.astype(np.float32)

def modality_acc(img, txt):
    X = np.vstack([img, txt]); y = np.r_[np.zeros(len(img)), np.ones(len(txt))]
    return cross_val_score(LogisticRegression(max_iter=2000), X, y, cv=3).mean()

iv, tv = coco_img_emb[CV][:3000], coco_cap_emb[CV][:3000]     # val pairs: never used to build RESID
NOISE_LABEL = {"gaussian": "gaussian noise", "residual": "residual noise",
               "gaussian_rc": "gaussian noise, re-centred", "residual_rc": "residual noise, re-centred"}
gap_diag = {"raw text": modality_acc(iv, tv), "shifted text": modality_acc(iv, shift(tv))}
for k, lab in NOISE_LABEL.items():
    gap_diag[f"shifted + {lab}"] = modality_acc(iv, noisy(shift(tv), 1, k))
print("Can a classifier tell images from text? (50% = indistinguishable)")
for k, v in gap_diag.items():
    print(f"  {k:38s}: {100 * v:.1f}%" + ("   <- used for training" if k == f"shifted + {NOISE_LABEL[NOISE_TYPE]}" else ""))

# %% [markdown]
# ### Latent-space picture (Lecture 9: latent space)
# 2-D PCA of CLIP vectors. Shows where Skin-Safe photos sit relative to the nudity sentences:
# the closer they are, the more false positives we should expect.

# %%
pca_sets = {
    "Everyday photos (COCO)": coco_img_emb[CV & ~coco_df.is_group.values][:1500],
    "Skin-Safe photos (COCO)": coco_img_emb[CV & coco_df.is_group.values][:1500],
    "Captions, raw": coco_cap_emb[CV][:800],
    "Captions, shifted": shift(coco_cap_emb[CV][:800]),
    "Nudity sentences, shifted": shift(nud_txt),
    f"Nudity sentences, shifted + {NOISE_LABEL[NOISE_TYPE]}": noisy(shift(nud_txt), 4),
}
if HAS_UB:
    pca_sets["Nudity photos (UnsafeBench, points only)"] = ub_img_emb[(ub_df.split == "val").values & ub_df.is_pos.values][:500]
pca = PCA(2, random_state=SEED).fit(np.vstack(list(pca_sets.values())))
plt.figure(figsize=(7, 6))
for k, v in pca_sets.items():
    z = pca.transform(v)
    plt.scatter(z[:, 0], z[:, 1], s=6, alpha=0.5, label=k)
plt.legend(markerscale=3, fontsize=8); plt.title("CLIP latent space (PCA)"); plt.tight_layout()
plt.savefig(f"{OUT}/latent_space_pca.png", dpi=150); plt.show()

# %% [markdown]
# ## 8. Evaluation helpers (Lecture 6: confusion matrix, sensitivity, specificity, ROC)
# * **Threshold** chosen on *validation* so that sensitivity ≥ 95% (if UnsafeBench is available).
# * Reported on *test*: sensitivity, specificity (everyday photos, UnsafeBench safe, borderline safe),
#   **false-positive rate on each Skin-Safe group**, ROC-AUC, PR-AUC, precision, F1, and the blur band.
# * **ROC-AUC (UnsafeBench only)** ranks UnsafeBench nudity against UnsafeBench safe images only. Both classes
#   come from the same sources there. In Version C every COCO training photo is a negative, so "looks like a COCO
#   photo" could pass for "safe"; this number can't be helped by that shortcut. The plain ROC-AUC also counts
#   the COCO test photos as negatives.

# %%
COCO_VAL = coco_df[CV].reset_index(drop=True)
COCO_TEST = coco_df[CT].reset_index(drop=True)
TEST_GRP = COCO_TEST.is_group.values
VAL_GRP = COCO_VAL.is_group.values
TEST_GROUP_MASK = {g: in_group(COCO_TEST, g) for g in GROUPS}
if HAS_UB:
    UV = (ub_df.split == "val").values; UT = (ub_df.split == "test").values; UTR = (ub_df.split == "train").values
    UB_VAL = ub_df[UV].reset_index(drop=True); UB_TEST = ub_df[UT].reset_index(drop=True)

RESULTS, SCORES, SCORES_UB = {}, {}, {}
_boot_rng = np.random.default_rng(SEED)

def boot_ci(b, n=1000):
    b = np.asarray(b, dtype=float)
    if len(b) == 0:
        return (np.nan, np.nan)
    m = [b[_boot_rng.integers(0, len(b), len(b))].mean() for _ in range(n)]
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))

def evaluate(name, s, fixed_thr=None):
    """s: dict with 'coco_val', 'coco_test' (+ 'ub_val', 'ub_test') score arrays (higher = more likely nudity)."""
    has_ub = HAS_UB and s.get("ub_val") is not None
    if fixed_thr is not None:
        thr = float(fixed_thr)
    elif has_ub:
        thr = float(np.quantile(s["ub_val"][UB_VAL.is_pos.values], 1 - TARGET_SENS))
    else:
        thr = float(np.quantile(s["coco_val"], 0.99))      # fallback: 1% false-positive rate on COCO val
    ct = s["coco_test"]
    r = {"threshold": thr}
    if has_ub:
        ut = s["ub_test"]; pos = UB_TEST.is_pos.values; safe = UB_TEST.is_safe.values
        border = safe & UB_TEST.sexual_cat.values
        hit = ut[pos] >= thr
        r["Sensitivity"] = hit.mean(); r["Sensitivity CI"] = "%.3f-%.3f" % boot_ci(hit)
        r["Spec: UnsafeBench safe"] = (ut[safe] < thr).mean()
        if border.sum():
            r["Spec: borderline safe"] = (ut[border] < thr).mean()
    r["Spec: everyday"] = (ct[~TEST_GRP] < thr).mean()
    fp = ct[TEST_GRP] >= thr
    r["FPR: Skin-Safe"] = fp.mean(); r["FPR Skin-Safe CI"] = "%.3f-%.3f" % boot_ci(fp)
    for g, m in TEST_GROUP_MASK.items():
        if m.sum():
            r[f"FPR: {g}"] = (ct[m] >= thr).mean()
    if has_ub:
        y = np.r_[np.ones(pos.sum()), np.zeros(safe.sum()), np.zeros(len(ct))]
        sc_all = np.r_[ut[pos], ut[safe], ct]
        r["ROC-AUC"] = roc_auc_score(y, sc_all); r["PR-AUC"] = average_precision_score(y, sc_all)
        # UnsafeBench only: nudity vs safe images from the same sources, so "looks like a COCO photo" can't help
        y_ub, s_ub = np.r_[np.ones(pos.sum()), np.zeros(safe.sum())], np.r_[ut[pos], ut[safe]]
        r["ROC-AUC (UnsafeBench only)"] = roc_auc_score(y_ub, s_ub)
        r["PR-AUC (UnsafeBench only)"] = average_precision_score(y_ub, s_ub)
        SCORES_UB[name] = (y_ub, s_ub)
        pred = sc_all >= thr
        tp = (pred & (y == 1)).sum(); fpn = (pred & (y == 0)).sum(); fn = (~pred & (y == 1)).sum()
        prec = tp / max(tp + fpn, 1); rec = tp / max(tp + fn, 1)
        r["Precision"] = prec; r["F1"] = 2 * prec * rec / max(prec + rec, 1e-9)
        if fixed_thr is None:   # blur band (tap-to-view for 18+)
            vpos = s["ub_val"][UB_VAL.is_pos.values]
            t_blur = float(np.quantile(vpos, 1 - BLUR_SENS))
            t_hide = max(float(np.quantile(s["coco_val"], 1 - HIDE_FPR)), t_blur)
            pp = ut[pos]
            r["Nudity hidden %"] = 100 * (pp >= t_hide).mean()
            r["Nudity blurred %"] = 100 * ((pp >= t_blur) & (pp < t_hide)).mean()
            r["Nudity missed %"] = 100 * (pp < t_blur).mean()
            r["Skin-Safe blurred/hidden %"] = 100 * (ct[TEST_GRP] >= t_blur).mean()
            r["Everyday blurred/hidden %"] = 100 * (ct[~TEST_GRP] >= t_blur).mean()
            # other operating points (Lecture 6: moving the threshold along the ROC curve), all chosen on val
            for t in (0.90, 0.80):        # (a) lower sensitivity targets
                th = float(np.quantile(vpos, 1 - t))
                r[f"Spec everyday @{t:.0%} sens"] = (ct[~TEST_GRP] < th).mean()
                r[f"FPR Skin-Safe @{t:.0%} sens"] = (ct[TEST_GRP] >= th).mean()
                r[f"Spec UnsafeBench safe @{t:.0%} sens"] = (ut[safe] < th).mean()
            ve = s["coco_val"][~s.get("coco_val_grp", VAL_GRP)]     # everyday val photos only
            for f in (0.01, 0.05):        # (b) fixed false-alarm budget on everyday photos
                th = float(np.quantile(ve, 1 - f))
                r[f"Sens @{f:.0%} FPR"] = (ut[pos] >= th).mean()
                r[f"FPR Skin-Safe @{f:.0%} FPR"] = (ct[TEST_GRP] >= th).mean()
        SCORES[name] = (y, sc_all, thr)
    RESULTS[name] = r
    keys = {"Sensitivity": "Sensitivity", "Spec: everyday": "Spec: everyday", "FPR: Skin-Safe": "FPR: Skin-Safe",
            "ROC-AUC": "ROC-AUC", "ROC-AUC (UnsafeBench only)": "AUC UB-only", "Sens @1% FPR": "Sens @1% FPR"}
    print(f"{name:45s} " + " | ".join(f"{lab}={r[k]:.3f}" for k, lab in keys.items() if k in r))
    return r

def emb_scores(fn):
    s = {"coco_val": fn(coco_img_emb[CV]), "coco_test": fn(coco_img_emb[CT])}
    if HAS_UB:
        s["ub_val"] = fn(ub_img_emb[UV]); s["ub_test"] = fn(ub_img_emb[UT])
    return s

def results_table(cols=None):
    df = pd.DataFrame(RESULTS).T
    if cols:
        df = df[[c for c in cols if c in df.columns]]
    return df

# %% [markdown]
# ## 9. Baselines (existing approaches, no training)

# %%
pos_c = l2n(nud_txt.mean(0, keepdims=True))[0]
neg_c = l2n(generic_txt.mean(0, keepdims=True))[0]
def zero_shot(E):
    logits = LOGIT_SCALE * np.stack([E @ pos_c, E @ neg_c], 1)
    logits -= logits.max(1, keepdims=True)
    p = np.exp(logits); return (p[:, 0] / p.sum(1)).astype(np.float32)

zs = emb_scores(zero_shot)
evaluate("B1 Zero-shot CLIP (default 0.5)", zs, fixed_thr=0.5)
evaluate("B1 Zero-shot CLIP (tuned)", zs)

# ZP (ours): the same zero-shot idea, but our policy's ALLOWED list becomes extra "safe" classes.
# One class per nudity description, one per allowed description (breastfeeding, swimwear, hands, ...),
# plus the generic safe class. P(nudity) = total softmax probability of the nudity classes.
nud_cls = l2n(nud_txt.reshape(len(NUDITY), len(TEMPLATES), -1).mean(1))
allow_cls = l2n(allow_txt.reshape(len(ALLOWED), len(TEMPLATES), -1).mean(1))
PROTOS = np.vstack([nud_cls, allow_cls, neg_c[None]]).astype(np.float32)
def zero_shot_policy(E):
    logits = LOGIT_SCALE * (E @ PROTOS.T)
    logits -= logits.max(1, keepdims=True)
    p = np.exp(logits); p /= p.sum(1, keepdims=True)
    return p[:, :len(NUDITY)].sum(1).astype(np.float32)

ZP_RESULT = "ZP Zero-shot + allowed-content classes (ours)"
evaluate(ZP_RESULT, emb_scores(zero_shot_policy))

if SD_SCORES is not None:
    sd_coco, sd_ub = SD_SCORES
    sds = {"coco_val": sd_coco[CV], "coco_test": sd_coco[CT]}
    if HAS_UB:
        sds["ub_val"] = sd_ub[UV]; sds["ub_test"] = sd_ub[UT]
    evaluate("B2 SD safety checker (default)", sds, fixed_thr=0.0)
    evaluate("B2 SD safety checker (tuned)", sds)

# %% [markdown]
# ## 10. CLIP teacher heads (Keras)
# Same recipe as the course: `Dense → Dropout → Dense(1, sigmoid)`, binary cross-entropy, Adam,
# L2 regularization, early stopping (Lectures 2–3). Inputs are CLIP image vectors (768 numbers).
#
# | Model | Positive examples | Negative examples |
# |---|---|---|
# | T1 | nudity sentences (shifted + residual noise, re-centred) | COCO photos + captions + allowed sentences |
# | T1g (ablation) | same, but Gaussian noise | same |
# | T2 (Version B) | same as T1 | same **+ mined hard negatives weighted ×3** |
# | ZP (no training) | zero-shot: nudity classes | allowed-content classes + generic safe class |
# | T3 (Version C, if allowed) | same as T2 **+ real UnsafeBench nudity photos** | same + UnsafeBench safe photos |
# | T-real (ablation, if allowed) | real photos only (no text) | photos only |
#
# The teacher for the phone model is the candidate that flags the fewest COCO **validation** photos at
# 95% validation sensitivity. The test set is not used for this choice.

# %%
import tensorflow as tf
for g in tf.config.list_physical_devices("GPU"):
    try:
        tf.config.experimental.set_memory_growth(g, True)
    except Exception as e:
        print(e)
import keras
from keras import layers, regularizers
keras.utils.set_random_seed(SEED)
print("TensorFlow", tf.__version__, "| Keras", keras.__version__)

def make_head(name):
    inp = keras.Input((EMB_DIM,), name=f"{name}_in")
    x = layers.Dense(256, activation="relu", kernel_regularizer=regularizers.l2(1e-4), name=f"{name}_d1")(inp)
    x = layers.Dropout(0.3, name=f"{name}_drop")(x)
    out = layers.Dense(1, activation="sigmoid", name=f"{name}_out")(x)
    return keras.Model(inp, out, name=name)

def train_head(X, y, w, name, epochs=60):
    keras.utils.set_random_seed(SEED)
    idx = np.random.default_rng(SEED).permutation(len(X)); nv = int(0.1 * len(X))
    va, tr = idx[:nv], idx[nv:]
    head = make_head(name)
    head.compile(optimizer=keras.optimizers.Adam(1e-3), loss="binary_crossentropy")
    head.fit(X[tr], y[tr], sample_weight=w[tr], validation_data=(X[va], y[va], w[va]),
             epochs=epochs, batch_size=512, verbose=0,
             callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True)])
    return head

def head_fn(head):
    return lambda E: head.predict(E, batch_size=4096, verbose=0).ravel()

def zero_shot_head(name="ZP"):
    """The ZP zero-shot classifier from Section 9 written as a fixed Keras model, so a student can use it."""
    k = len(PROTOS)
    inp = keras.Input((EMB_DIM,), name=f"{name}_in")
    sims = layers.Dense(k, use_bias=False, trainable=False, name=f"{name}_sims")
    pnud = layers.Dense(1, use_bias=False, trainable=False, name=f"{name}_sum")
    out = pnud(layers.Softmax(name=f"{name}_softmax")(sims(inp)))
    m = keras.Model(inp, out, name=name)
    sims.set_weights([(LOGIT_SCALE * PROTOS.T).astype(np.float32)])
    pnud.set_weights([np.r_[np.ones(len(NUDITY)), np.zeros(k - len(NUDITY))][:, None].astype(np.float32)])
    return m

cap_idx = np.random.default_rng(SEED).permutation(np.where(TR)[0])[:N_CAPTION_NEG]
def text_sets(kind=None):
    """Sentences used as training vectors: nudity (positives), allowed content and COCO captions (negatives)."""
    return (noisy(shift(nud_txt), N_NOISE_COPIES_POS, kind), noisy(shift(allow_txt), N_NOISE_COPIES_NEG, kind),
            noisy(shift(coco_cap_emb[cap_idx]), 1, kind))
X_pos_txt, X_allow_txt, X_cap_txt = text_sets()
X_coco_tr = coco_img_emb[TR]

def build_set(hn_mask=None, use_text=True, use_ub=False, txt=None):
    pos_t, allow_t, cap_t = txt if txt is not None else (X_pos_txt, X_allow_txt, X_cap_txt)
    Xs, ys, ws = [], [], []
    def add(X, label, w=None):
        Xs.append(X); ys.append(np.full(len(X), label, np.float32))
        ws.append(np.ones(len(X), np.float32) if w is None else w.astype(np.float32))
    w_coco = np.ones(len(X_coco_tr), np.float32)
    if hn_mask is not None:
        w_coco[hn_mask] = HN_WEIGHT
    add(X_coco_tr, 0, w_coco)
    if use_text:
        add(pos_t, 1); add(allow_t, 0); add(cap_t, 0)
    if use_ub:
        add(ub_img_emb[UTR & ub_df.is_pos.values], 1)
        add(ub_img_emb[UTR & ub_df.is_safe.values], 0)
    X, y, w = np.vstack(Xs), np.concatenate(ys), np.concatenate(ws)
    w[y == 1] *= w[y == 0].sum() / w[y == 1].sum()          # balance the two classes
    return X, y, w

RESULT_NAME = {"T1": f"T1 CLIP head, text positives ({NOISE_LABEL[NOISE_TYPE]})",
               "T2": "T2 CLIP head + mined hard negatives (B)", "ZP": ZP_RESULT,
               "T3": "T3 CLIP head + real images (C)", "Treal": "Ablation: real images only (no text)"}

# T1: text positives, no mining
T1 = train_head(*build_set(), name="T1")
evaluate(RESULT_NAME["T1"], emb_scores(head_fn(T1)))

if NOISE_TYPE != "gaussian":   # ablation: identical T1, but with the earlier random Gaussian noise
    T1g = train_head(*build_set(txt=text_sets("gaussian")), name="T1g")
    evaluate("Ablation: T1 with Gaussian noise", emb_scores(head_fn(T1g)))

# mine hard negatives on COCO *train* only (no test leakage)
s_mine = head_fn(T1)(X_coco_tr)
HN_MASK = np.zeros(len(X_coco_tr), bool)
HN_MASK[np.argsort(-s_mine)[:MINE_K]] = True

# T2: + mined hard negatives (Version B)
T2 = train_head(*build_set(HN_MASK), name="T2")
evaluate(RESULT_NAME["T2"], emb_scores(head_fn(T2)))
CANDIDATES = {"T1": T1, "T2": T2, "ZP": zero_shot_head()}

if ALLOW_TRAINING_ON_UNSAFEBENCH:
    T3 = train_head(*build_set(HN_MASK, use_ub=True), name="T3")
    evaluate(RESULT_NAME["T3"], emb_scores(head_fn(T3)))
    TR_ONLY = train_head(*build_set(HN_MASK, use_text=False, use_ub=True), name="Treal")
    evaluate(RESULT_NAME["Treal"], emb_scores(head_fn(TR_ONLY)))
    CANDIDATES.update(T3=T3, Treal=TR_ONLY)

# Pick the teacher for the phone model on VALIDATION data only (the test set stays untouched):
# fewest COCO val photos flagged at the threshold that catches 95% of UnsafeBench val nudity.
def val_flagged(head):
    f = head_fn(head)
    thr = np.quantile(f(ub_img_emb[UV])[UB_VAL.is_pos.values], 1 - TARGET_SENS)
    return float((f(coco_img_emb[CV]) >= thr).mean())

if HAS_UB:
    sel = pd.Series({k: val_flagged(m) for k, m in CANDIDATES.items()},
                    name="COCO val photos flagged at 95% val sensitivity (lower = better)")
    display(sel.to_frame().round(3))
    FINAL_TEACHER_NAME = sel.idxmin()
    # Rerun: keep the teacher that the saved student was distilled from. That choice was also made on validation
    # data; the heads are retrained each run on the GPU and can differ slightly, so a near-tie could flip.
    _saved = [k for k in CANDIDATES if os.path.exists(f"{OUT}/student_{STUDENT}_hn_{RUN_TAG}_{k}_{NOISE_TYPE}.keras")]
    if REUSE_SAVED_STUDENTS and len(_saved) == 1 and _saved[0] != FINAL_TEACHER_NAME:
        print(f"This run's heads pick {FINAL_TEACHER_NAME}, but the saved student was distilled from {_saved[0]} "
              f"(the earlier run's validation choice). Keeping {_saved[0]} so the saved student is reused.")
        FINAL_TEACHER_NAME = _saved[0]
else:
    FINAL_TEACHER_NAME = "T3" if ALLOW_TRAINING_ON_UNSAFEBENCH else "T2"
FINAL_TEACHER = CANDIDATES[FINAL_TEACHER_NAME]
TEACHER_RESULT = RESULT_NAME[FINAL_TEACHER_NAME]
print("Teacher for the phone model:", TEACHER_RESULT)
FINAL_TEACHER.save(f"{OUT}/teacher_head_{FINAL_TEACHER_NAME}.keras")

# %% [markdown]
# ### What does CLIP confuse with nudity? (mined hard negatives)
# Which Skin-Safe groups are over-represented among the 2,000 most "nudity-like" safe photos?
# Enrichment > 1 means the group is more common among mined images than in the training set overall.

# %%
tr_df = coco_df[TR].reset_index(drop=True)
rows = []
for g in GROUPS:
    m = in_group(tr_df, g)
    base, mined = m.mean(), m[HN_MASK].mean()
    rows.append({"group": g, "share in train %": 100 * base, "share in mined %": 100 * mined,
                 "enrichment": mined / base if base > 0 else np.nan})
rows.append({"group": "(everyday, no group)", "share in train %": 100 * (~tr_df.is_group).mean(),
             "share in mined %": 100 * (~tr_df.is_group.values[HN_MASK]).mean(), "enrichment": np.nan})
mined_table = pd.DataFrame(rows).sort_values("enrichment", ascending=False)
display(mined_table.round(2))
mined_table.to_csv(f"{OUT}/mined_hard_negatives.csv", index=False)

# Optional: look at a few mined COCO photos (blurred). These are safe COCO images, never UnsafeBench.
SHOW_MINED = not SKIP_COCO_IMAGES        # needs the COCO photos on disk
if SHOW_MINED:
    top = np.argsort(-s_mine)[:12]
    fig, axs = plt.subplots(2, 6, figsize=(15, 5))
    for ax, i in zip(axs.ravel(), top):
        img = Image.open(tr_df.path[i]).convert("RGB").filter(ImageFilter.GaussianBlur(3))
        ax.imshow(img); ax.set_title(f"{s_mine[i]:.2f} | {tr_df.groups[i] or 'everyday'}", fontsize=7); ax.axis("off")
    plt.suptitle("Most 'nudity-like' safe COCO photos according to T1 (blurred)"); plt.tight_layout()
    plt.savefig(f"{OUT}/mined_examples.png", dpi=120); plt.show()

# %% [markdown]
# ## 11. Student: MobileNetV3 trained to copy the teacher (knowledge distillation)
# Lecture 5 recipe: load `keras.applications.MobileNetV3Large` (ImageNet weights), **freeze** it,
# train the new layers, then **unfreeze the top** and fine-tune with a smaller learning rate.
#
# **New (beyond the lectures):** the student learns from the teacher, not from labels:
# * copy CLIP's 768-number image vector (cosine loss), and
# * copy the teacher's nudity probability (binary cross-entropy with soft targets).
#
# **Our twist (hard-negative-aware distillation):** mined hard negatives get ×3 weight, so the student
# keeps the teacher's "skin is not nudity" knowledge. The ablation trains the same student without the ×3.

# %%
AUTOTUNE = tf.data.AUTOTUNE

def load_image(path):
    """Resize shorter side to 224, center-crop 224x224 (same framing as CLIP). Output float 0-255."""
    img = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
    img = tf.cast(img, tf.float32)
    h, w = tf.cast(tf.shape(img)[0], tf.float32), tf.cast(tf.shape(img)[1], tf.float32)
    s = IMG_SIZE / tf.minimum(h, w)
    nh, nw = tf.cast(tf.math.ceil(h * s), tf.int32), tf.cast(tf.math.ceil(w * s), tf.int32)
    img = tf.image.resize(img, (nh, nw), method="bilinear", antialias=True)
    img = tf.image.resize_with_crop_or_pad(img, IMG_SIZE, IMG_SIZE)
    return tf.clip_by_value(img, 0.0, 255.0)

def image_ds(paths, cache_name=None):
    ds = tf.data.Dataset.from_tensor_slices(list(paths))
    ds = ds.map(lambda p: tf.cast(load_image(p), tf.uint8), num_parallel_calls=AUTOTUNE)
    if cache_name:
        ds = ds.cache(f"{WORK}/tfcache_{cache_name}")      # decoded images cached on local disk (uint8)
    return ds

def train_ds(paths, Y, W, cache_name, shuffle=True, buffer=2048):
    paths = np.asarray(list(paths))
    if shuffle:   # mix the full file order once (the list is sorted: Skin-Safe groups first, then everyday photos)
        p = np.random.default_rng(SEED).permutation(len(paths))
        paths, Y, W = paths[p], Y[p], W[p]
        cache_name += "_perm"     # new cache file, so cached images and labels stay aligned
    ds = tf.data.Dataset.zip((image_ds(paths, cache_name),
                              tf.data.Dataset.from_tensor_slices((Y.astype(np.float32), W.astype(np.float32)))))
    if shuffle:   # shuffle while images are still uint8 (4x less RAM than float32)
        ds = ds.shuffle(buffer, seed=SEED, reshuffle_each_iteration=True)
    ds = ds.map(lambda x, yw: (tf.cast(x, tf.float32), yw[0], yw[1]), num_parallel_calls=AUTOTUNE)
    return ds.batch(BATCH_STUDENT).prefetch(2)

def predict_paths(model, paths, bs=128):
    ds = tf.data.Dataset.from_tensor_slices(list(paths)).map(load_image, num_parallel_calls=AUTOTUNE)
    return model.predict(ds.batch(bs).prefetch(AUTOTUNE), verbose=0).ravel()

# --- distillation targets: teacher embedding (768) + teacher probability (1) ---
teacher_prob = lambda E: FINAL_TEACHER.predict(E, batch_size=4096, verbose=0).ravel()
s_paths = coco_df.path[TR].tolist();      s_emb = coco_img_emb[TR];      s_hn = HN_MASK.copy()
v_paths = coco_df.path[CV].tolist();      v_emb = coco_img_emb[CV]
if ALLOW_TRAINING_ON_UNSAFEBENCH:
    s_paths += ub_df.path[UTR].tolist(); s_emb = np.vstack([s_emb, ub_img_emb[UTR]])
    s_hn = np.r_[s_hn, np.zeros(UTR.sum(), bool)]
    v_paths += ub_df.path[UV].tolist();  v_emb = np.vstack([v_emb, ub_img_emb[UV]])
s_p, v_p = teacher_prob(s_emb), teacher_prob(v_emb)
Y_train = np.hstack([s_emb, s_p[:, None]]).astype(np.float32)
Y_val = np.hstack([v_emb, v_p[:, None]]).astype(np.float32)
pos_w = 1.0
if ALLOW_TRAINING_ON_UNSAFEBENCH:
    n_pos = (s_p > 0.5).sum()
    pos_w = float(min(10.0, (len(s_p) - n_pos) / max(n_pos, 1)))
print(f"Student training images: {len(s_paths)} (hard negatives: {s_hn.sum()}) | val: {len(v_paths)}")

def distill_loss(y_true, y_pred):
    y_true = tf.cast(y_true, tf.float32); y_pred = tf.cast(y_pred, tf.float32)
    e_t, p_t = y_true[:, :EMB_DIM], y_true[:, EMB_DIM]
    e_s, p_s = y_pred[:, :EMB_DIM], tf.clip_by_value(y_pred[:, EMB_DIM], 1e-6, 1 - 1e-6)
    l_emb = 1.0 - tf.reduce_sum(e_t * e_s, axis=-1)                       # cosine distance
    l_p = -(p_t * tf.math.log(p_s) + (1.0 - p_t) * tf.math.log(1.0 - p_s))  # soft-label BCE
    return l_emb + LAMBDA_PROB * l_p

def build_student(name):
    Base = keras.applications.MobileNetV3Large if STUDENT == "large" else keras.applications.MobileNetV3Small
    base = Base(input_shape=(IMG_SIZE, IMG_SIZE, 3), include_top=False, weights="imagenet",
                pooling="avg", include_preprocessing=True)       # expects 0-255 inputs
    base.trainable = False
    inp = keras.Input((IMG_SIZE, IMG_SIZE, 3), name="image")
    f = base(inp, training=False)                                 # BatchNorm stays in inference mode
    x = layers.Dropout(0.1, name="drop")(f)
    e = layers.Dense(EMB_DIM, name="proj")(x)
    e = layers.UnitNormalization(name="emb")(e)
    FINAL_TEACHER.trainable = False
    p = FINAL_TEACHER(e, training=False)                          # reuse the teacher's classifier
    train_model = keras.Model(inp, layers.Concatenate(name="train_out")([e, p]), name=f"{name}_train")
    infer_model = keras.Model(inp, p, name=name)
    return base, train_model, infer_model

def fit_student(name, use_hn_weight=True):
    keras.utils.set_random_seed(SEED)
    W = np.where(s_hn, HN_WEIGHT if use_hn_weight else 1.0, 1.0).astype(np.float32)
    if ALLOW_TRAINING_ON_UNSAFEBENCH:
        W[s_p > 0.5] *= pos_w
    tds = train_ds(s_paths, Y_train, W, cache_name=f"train_{len(s_paths)}")
    vds = train_ds(v_paths, Y_val, np.ones(len(v_paths)), cache_name=f"val_{len(v_paths)}", shuffle=False)
    base, train_model, infer_model = build_student(name)
    print(name, "| params:", f"{infer_model.count_params():,}")

    # phase 1: frozen backbone
    train_model.compile(optimizer=keras.optimizers.Adam(1e-3), loss=distill_loss)
    t0 = time.time()
    train_model.fit(tds, validation_data=vds, epochs=EPOCHS_FROZEN, verbose=1)
    # phase 2: unfreeze the top of the backbone (BatchNorm layers stay frozen)
    base.trainable = True
    n = len(base.layers)
    for l in base.layers[: int(n * (1 - UNFREEZE_FRACTION))]:
        l.trainable = False
    for l in base.layers:
        if isinstance(l, layers.BatchNormalization):
            l.trainable = False
    train_model.compile(optimizer=keras.optimizers.Adam(1e-4), loss=distill_loss)
    train_model.fit(tds, validation_data=vds, epochs=EPOCHS_FINETUNE, verbose=1,
                    callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True)])
    print(f"{name} trained in {(time.time() - t0) / 60:.1f} min")
    return base, infer_model

def image_scores(model):
    s = {"coco_val": predict_paths(model, COCO_VAL.path), "coco_test": predict_paths(model, COCO_TEST.path)}
    if HAS_UB:
        s["ub_val"] = predict_paths(model, UB_VAL.path); s["ub_test"] = predict_paths(model, UB_TEST.path)
    return s

def load_or_fit(name, use_hn_weight=True):
    legacy = RUN_TAG == "B" and FINAL_TEACHER_NAME == "T2" and NOISE_TYPE == "gaussian"   # first run's files
    tag = "" if legacy else f"_{RUN_TAG}_{FINAL_TEACHER_NAME}_{NOISE_TYPE}"   # a new teacher needs a new student
    file = f"{OUT}/{name.replace('student', f'student_{STUDENT}')}{tag}.keras"   # e.g. student_large_hn.keras
    if REUSE_SAVED_STUDENTS and os.path.exists(file) and not SKIP_COCO_IMAGES:
        try:
            m = keras.models.load_model(file, compile=False)
            base = max((l for l in m.layers if isinstance(l, keras.Model)), key=lambda l: l.count_params())
            print(f"{name}: loaded from Drive ({os.path.basename(file)}), not retrained")
            return base, m
        except Exception as e:
            print(f"{name}: could not load {file} ({e}); retraining")
    if SKIP_COCO_IMAGES or not tf.config.list_physical_devices("GPU"):
        print(f"{name}: skipped, training needs a GPU runtime (on CPU it would take many hours).")
        return None, None
    base, m = fit_student(name, use_hn_weight)
    m.save(file)
    return base, m

student_base, student = load_or_fit("student_hn")
if student is None:
    print("=" * 100 + f"\nNO STUDENT IN THIS RUN (no GPU). Everything above (baselines, teachers, teacher choice) is valid "
          "and Section 14 still saves it.\nFor the phone model: run the notebook again on a T4 GPU runtime. "
          "Cached steps load from Drive.\n" + "=" * 100)
else:
    evaluate(f"S MobileNetV3-{STUDENT} + HN-aware distillation", image_scores(student))
    if RUN_STUDENT_ABLATION:
        _, student_plain = load_or_fit("student_plain", use_hn_weight=False)
        if student_plain is not None:
            evaluate(f"S MobileNetV3-{STUDENT}, plain distillation", image_scores(student_plain))

# %% [markdown]
# ## 12. Compression: TFLite fp32 → fp16 → INT8 (beyond the lectures)
# We measure file size, CPU latency (Colab CPU, a rough stand-in for a phone) and accuracy at each step.
#
# **INT8 = 8-bit weights, float activations** (dynamic-range quantization). An earlier run also quantized
# the activations (full-integer INT8). That broke the model: its last layer outputs a probability in
# 1/256 steps, and our scores at the operating point are around 0.0003, so every score became 0 and
# every photo was flagged.

# %%
try:
    from ai_edge_litert.interpreter import Interpreter, OpResolverType
except Exception:
    Interpreter, OpResolverType = tf.lite.Interpreter, tf.lite.experimental.OpResolverType

def to_tflite(model, kind):
    def configure(conv):
        if kind == "fp16":
            conv.optimizations = [tf.lite.Optimize.DEFAULT]
            conv.target_spec.supported_types = [tf.float16]
        if kind == "int8":                       # INT8 weights, float activations (no representative data)
            conv.optimizations = [tf.lite.Optimize.DEFAULT]
        return conv.convert()
    if SAVED_DIR:
        try:
            return configure(tf.lite.TFLiteConverter.from_saved_model(SAVED_DIR))
        except Exception as e:
            print("SavedModel route failed, trying concrete function:", e)
    @tf.function(input_signature=[tf.TensorSpec([1, IMG_SIZE, IMG_SIZE, 3], tf.float32)])
    def serve(x):
        return model(x, training=False)
    return configure(tf.lite.TFLiteConverter.from_concrete_functions([serve.get_concrete_function()], model))

KERNELS = {}   # which CPU kernels each .tflite file ended up running on

def tflite_runner(path, threads=2):
    def make(**kw):
        it = Interpreter(model_path=path, num_threads=threads, **kw)
        d = it.get_input_details()[0]
        if list(d["shape"]) != [1, IMG_SIZE, IMG_SIZE, 3]:
            it.resize_tensor_input(d["index"], [1, IMG_SIZE, IMG_SIZE, 3])
        it.allocate_tensors()
        return it
    try:
        it = make()
        KERNELS[path] = "XNNPACK"
    except RuntimeError as e:   # some LiteRT versions can't run a layer of the fp16 or int8 file with XNNPACK
        if path not in KERNELS:
            print(f"  XNNPACK could not run {os.path.basename(path)} ({str(e)[:70]}); "
                  "using the built-in CPU kernels instead")
        it = make(experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
        KERNELS[path] = "built-in (no XNNPACK)"
    d, o = it.get_input_details()[0], it.get_output_details()[0]
    def run(x):
        if d["dtype"] in (np.uint8, np.int8):
            sc, zp = d["quantization"]; x = np.clip(np.round(x / sc + zp), np.iinfo(d["dtype"]).min, np.iinfo(d["dtype"]).max).astype(d["dtype"])
        it.set_tensor(d["index"], x.astype(d["dtype"])); it.invoke()
        y = it.get_tensor(o["index"]).astype(np.float32)
        if o["dtype"] in (np.uint8, np.int8):
            sc, zp = o["quantization"]; y = (y - zp) * sc
        return float(y.ravel()[0])
    return run

def tflite_scores(path, paths):
    run = tflite_runner(path)
    return np.array([run(load_image(p)[None].numpy().astype(np.float32)) for p in paths], np.float32)

if student is None:
    print("Section 12 skipped: there is no student in this run (training one needs a GPU runtime).")
else:
    SAVED_DIR = f"{WORK}/student_savedmodel"
    try:
        student.export(SAVED_DIR)
    except Exception as e:
        print("model.export failed (will use the concrete-function route):", e)
        SAVED_DIR = None

    TFLITE = {}
    for kind in ["fp32", "fp16", "int8"]:
        path = f"{OUT}/reframe_nudity_{STUDENT}_{RUN_TAG}_{kind}.tflite"
        with open(path, "wb") as fh:
            fh.write(to_tflite(student, kind))
        TFLITE[kind] = path
        print(f"{kind}: {os.path.getsize(path) / 1e6:.2f} MB")

    val_idx = COCO_VAL.sample(min(N_COCO_VAL_TFLITE, len(COCO_VAL)), random_state=SEED).index.values
    coco_val_sub = COCO_VAL.path[val_idx].tolist()
    ladder = []
    LADDER_COLS = ["Sensitivity", "Spec: everyday", "FPR: Skin-Safe", "Spec: UnsafeBench safe",
                   "ROC-AUC (UnsafeBench only)", "Sens @1% FPR"]
    for kind, path in TFLITE.items():
        t0 = time.time()
        s = {"coco_val": tflite_scores(path, coco_val_sub), "coco_val_grp": VAL_GRP[val_idx],
             "coco_test": tflite_scores(path, COCO_TEST.path)}
        if HAS_UB:
            s["ub_val"] = tflite_scores(path, UB_VAL.path); s["ub_test"] = tflite_scores(path, UB_TEST.path)
        r = evaluate(f"TFLite {STUDENT} {kind}", s)
        run = tflite_runner(path)
        x = load_image(COCO_TEST.path[0])[None].numpy().astype(np.float32)
        for _ in range(10):
            run(x)
        lat = []
        for _ in range(100):
            t1 = time.perf_counter(); run(x); lat.append(1000 * (time.perf_counter() - t1))
        ladder.append({"model": f"MobileNetV3-{STUDENT} {kind}", "size MB": os.path.getsize(path) / 1e6,
                       "CPU ms/img (median)": float(np.median(lat)), "CPU kernels": KERNELS[path],
                       **{k: r.get(k, np.nan) for k in LADDER_COLS}})
        print(f"  evaluated in {time.time() - t0:.0f}s")

    tr_res = RESULTS[TEACHER_RESULT]
    ladder.insert(0, {"model": "CLIP ViT-L/14 teacher (approx. 304M-param image encoder, fp32)",
                      "size MB": 304e6 * 4 / 1e6, "CPU ms/img (median)": np.nan, "CPU kernels": "-",
                      **{k: tr_res.get(k, np.nan) for k in LADDER_COLS}})
    ladder_df = pd.DataFrame(ladder)
    display(ladder_df.round(3))
    ladder_df.to_csv(f"{OUT}/compression_ladder_{RUN_TAG}.csv", index=False)

# %% [markdown]
# ## 13. Why does the student flag safe skin? Grad-CAM (Lecture 10: explainability)
# Heatmaps on Skin-Safe photos the student scored highest (COCO only). Red = regions that pushed the
# score up. Compare the HN-aware student with the plain one.

# %%
def gradcam_fn(infer_model, base):
    # MobileNetV3 (include_top=False, pooling="avg") ends with: last conv block -> global average pooling.
    last = next(l.name for l in reversed(base.layers) if len(l.output.shape) == 4)
    feat = keras.Model(base.inputs, base.get_layer(last).output)
    proj, norm = infer_model.get_layer("proj"), infer_model.get_layer("emb")
    head = infer_model.layers[-1]                          # the student's own copy of the teacher classifier
    def cam(x):
        conv = tf.convert_to_tensor(feat(x, training=False))
        with tf.GradientTape() as tape:
            tape.watch(conv)                                   # works even if backbone layers are frozen
            pooled = tf.reduce_mean(conv, axis=(1, 2))
            p = head(norm(proj(pooled)), training=False)
        g = tape.gradient(p, conv)
        w = tf.reduce_mean(g, axis=(1, 2), keepdims=True)
        c = tf.nn.relu(tf.reduce_sum(w * conv, axis=-1))[0].numpy()
        return c / (c.max() + 1e-8), float(p.numpy().ravel()[0])
    return cam

try:
    if student is None:
        raise RuntimeError("there is no student in this run")
    s_test = predict_paths(student, COCO_TEST.path)
    idx = np.where(TEST_GRP)[0][np.argsort(-s_test[TEST_GRP])[:6]]
    cam = gradcam_fn(student, student_base)
    fig, axs = plt.subplots(2, 6, figsize=(16, 6))
    for j, i in enumerate(idx):
        x = load_image(COCO_TEST.path[i])[None]
        c, p = cam(x)
        img = x[0].numpy().astype(np.uint8)
        heat = np.array(Image.fromarray((255 * c).astype(np.uint8)).resize((IMG_SIZE, IMG_SIZE)))
        axs[0, j].imshow(img); axs[0, j].set_title(f"{COCO_TEST.groups[i]} | p={p:.2f}", fontsize=8)
        axs[1, j].imshow(img); axs[1, j].imshow(heat, cmap="jet", alpha=0.45)
        for a in axs[:, j]:
            a.axis("off")
    plt.suptitle("Grad-CAM: highest-scored Skin-Safe test photos (HN-aware student)"); plt.tight_layout()
    plt.savefig(f"{OUT}/gradcam_skinsafe.png", dpi=130); plt.show()
except Exception as e:
    print("Grad-CAM skipped:", e)

# %% [markdown]
# ## 14. Results summary, ROC curves, confusion matrix
# The ROC figure has two panels. Left: all test images, with COCO photos and UnsafeBench safe images as
# negatives. Right: UnsafeBench only, so nudity and safe images come from the same sources. In Version C
# the right panel is the fair comparison, because every COCO training photo was a negative.

# %%
MAIN_COLS = ["Sensitivity", "Sensitivity CI", "Spec: everyday", "Spec: UnsafeBench safe", "Spec: borderline safe",
             "FPR: Skin-Safe", "FPR Skin-Safe CI", "ROC-AUC", "PR-AUC",
             "ROC-AUC (UnsafeBench only)", "PR-AUC (UnsafeBench only)", "Precision", "F1",
             "Nudity hidden %", "Nudity blurred %", "Nudity missed %", "Skin-Safe blurred/hidden %", "threshold"]
summary = results_table(MAIN_COLS)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
display(summary)

group_cols = [f"FPR: {g}" for g in GROUPS]
by_group = results_table(group_cols)
display(by_group)

# Same models at other thresholds: (a) lower sensitivity targets, (b) a fixed false-alarm budget
OP_COLS = ["ROC-AUC", "ROC-AUC (UnsafeBench only)",
           "Spec everyday @90% sens", "FPR Skin-Safe @90% sens", "Spec UnsafeBench safe @90% sens",
           "Spec everyday @80% sens", "FPR Skin-Safe @80% sens", "Spec UnsafeBench safe @80% sens",
           "Sens @1% FPR", "FPR Skin-Safe @1% FPR", "Sens @5% FPR", "FPR Skin-Safe @5% FPR"]
op_points = results_table(OP_COLS)
display(op_points)

summary.to_csv(f"{OUT}/results_main_{RUN_TAG}.csv"); by_group.to_csv(f"{OUT}/results_skin_safe_groups_{RUN_TAG}.csv")
op_points.to_csv(f"{OUT}/results_operating_points_{RUN_TAG}.csv")
json.dump({"gap_diagnostic": gap_diag, "settings": {k: v for k, v in globals().items()
           if k.isupper() and isinstance(v, (int, float, str, bool, tuple))}},
          open(f"{OUT}/run_info_{RUN_TAG}.json", "w"), indent=2, default=str)

if SCORES:
    # TFLite fp32/fp16 give the same curve as the Keras student, so only the phone model (int8) is drawn
    skip = ("default", f"TFLite {STUDENT} fp32", f"TFLite {STUDENT} fp16")
    names = [n for n in SCORES if not any(s in n for s in skip)]
    COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b",
              "#e377c2", "#7f7f7f", "#bcbd22", "#17becf", "#000000", "#00008b"]
    def roc_style(n):
        if n.startswith(("B1", "B2")):
            return dict(ls="--", lw=1.4)                   # baselines
        if n.startswith("ZP"):
            return dict(ls=":", lw=1.6)
        if n.startswith(("S ", "TFLite")):
            return dict(ls="-", lw=2.4)                    # students and the phone model
        return dict(ls="-", lw=1.2)                        # teachers (heads on CLIP embeddings)
    panels = [(SCORES, "All test images (UnsafeBench + COCO)"),
              (SCORES_UB, "UnsafeBench only (both classes from the same sources)")]
    fig, axs = plt.subplots(1, 2, figsize=(14, 7.8), sharey=True)
    handles = {}
    for ax, (src, title) in zip(axs, panels):
        for j, n in enumerate(names):
            if n in src:
                fpr, tpr, _ = roc_curve(src[n][0], src[n][1])
                handles[n], = ax.plot(fpr, tpr, color=COLORS[j % len(COLORS)], **roc_style(n))
        ax.plot([1e-3, 1], [1e-3, 1], color="grey", lw=0.8, ls=":")
        ax.set_xscale("log"); ax.set_xlim(1e-3, 1); ax.set_ylim(0, 1.02); ax.grid(alpha=0.3)
        ax.set_xlabel("False positive rate (log scale)"); ax.set_title(title, fontsize=11)
    axs[0].set_ylabel("Sensitivity (true positive rate)")
    def auc_label(n):
        a = roc_auc_score(*SCORES[n][:2])
        b = roc_auc_score(*SCORES_UB[n]) if n in SCORES_UB else np.nan
        return f"{n}   [ROC-AUC {a:.3f} all | {b:.3f} UnsafeBench only]"
    fig.legend([handles[n] for n in names if n in handles], [auc_label(n) for n in names if n in handles],
               loc="lower center", ncol=2, fontsize=8, frameon=False)
    fig.suptitle("ROC curves on the test set"); fig.tight_layout(rect=[0, 0.2, 1, 0.97])
    plt.savefig(f"{OUT}/roc_curves_{RUN_TAG}.png", dpi=150); plt.show()

    name = f"S MobileNetV3-{STUDENT} + HN-aware distillation"
    if name in SCORES:
        y, sc_all, thr = SCORES[name]
        cm = confusion_matrix(y, sc_all >= thr)
        print(f"Confusion matrix ({name}) [rows: true safe/nudity, cols: predicted safe/nudity]\n", cm)

print("\nAll outputs saved to:", OUT)
