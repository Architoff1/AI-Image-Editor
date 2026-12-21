# settings.py: every model name and number in one place. (v3.1: Google Colab, one T4 GPU, fixed ngrok address)
import os

VERSION = "3.1.4"

ON_COLAB = os.path.isdir("/content")

# Editing model: reads the photo and the sentence as typed. No rules, no operation list.
EDIT_MODEL_ID = os.environ.get("EDIT_MODEL_ID", "black-forest-labs/FLUX.2-klein-4B")  # or a local folder   # Apache-2.0, not gated
EDIT_STEPS = 4            # klein 4B is distilled: 4 steps is what its makers use
EDIT_GUIDANCE = 1.0       # distilled model: guidance stays at 1.0
MAX_PIXELS = 1024 * 1024  # the model works at up to about 1 megapixel; bigger photos are scaled down and back up

# Number format. The T4 has no native bfloat16, so "auto" tries float16 first (fast on a T4) and switches
# to bfloat16 if float16 gives a blank or broken picture (see engine.choose_dtype).
EDIT_DTYPE = os.environ.get("EDIT_DTYPE", "auto")     # "auto", "float16" or "bfloat16"

# How the model is placed on the GPU.
#   "gpu_te4bit": transformer (7.75 GB) on the GPU, text encoder squeezed to 4-bit (~2.5 GB) also on the GPU.
#                 Fits a 15 GB T4 with no offload, and needs little normal memory (Colab has ~12 GB).
#   "offload":    full-precision parts moved to the GPU only while used (needs ~17 GB normal memory).
#   "gpu":        everything on the GPU at full precision (needs a 24 GB GPU, e.g. L4).
EDIT_LOAD = os.environ.get("EDIT_LOAD", "gpu_te4bit")

# Where the model runs. "local": this machine's GPU (Colab). "space": a public Hugging Face Space (few edits
# a day). "modal": our own Modal GPU (needs a card on the Modal account).
EDIT_BACKEND = os.environ.get("EDIT_BACKEND", "local")
EDIT_SPACE = os.environ.get("EDIT_SPACE", "black-forest-labs/FLUX.2-klein-4B")
SPACE_MAX_SIDE = 1024         # the Space accepts 256..1024 per side
MODAL_APP = "drdo-image-editor"

# Protection: what you list under "Keep unchanged" is found and copied back from the original after the edit.
# Faces use OpenCV's YuNet detector (small, CPU). SAM 3 can find any word but is gated and large: off by default.
SAM3_ID = "facebook/sam3"
SAM_THRESHOLD = 0.4
USE_SAM3 = os.environ.get("USE_SAM3", "0") == "1"
PROTECT_DEFAULT = "face"
# "core": eyebrows to chin from face landmarks, so hats, hair and glasses can still be added. "full": the head oval.
FACE_AREA = os.environ.get("FACE_AREA", "core")
# Kept areas take on the edit's new lighting (colour statistics only, never shape); limits keep it a lighting change
MATCH_LIGHT = True
LIGHT_SHIFT_MAX = 90.0        # largest lighting change copied onto a kept pixel (0-255 per colour)
LIGHT_SMOOTH = 0.12           # lighting is taken from the edit blurred by this share of the face size
REFINE_FACE = True
ALIGN_FACES = True            # if the model moved/resized the person, move the kept face onto the new spot
ALIGN_MIN_SHIFT = 0.04        # ignore moves smaller than this share of the eye distance
CHROMA_TOLERANCE = 0.15       # colourfulness change smaller than this is ignored
CHROMA_RATIO_MAX = 1.3        # never make a kept face more than 1.3x as colourful            # cut the face oval down to the person's pixels (no background copied back)
PROTECT_GROW_PX = 6           # grow the protected area a little so its edge is covered
PROTECT_BLUR_PX = 7           # soft edge so the copied-back area blends in
FEATHER_INSIDE = True         # soft edge inside the kept area: nothing outside it is copied back

# Face-edit hint: after allowing for lighting/position, if more than FACE_CHANGE_HINT % of the face differs by more
# than FACE_CHANGE_PIXEL (0-255), the page says the model changed the face itself and offers the model's version.
# Measured 2026-12-20 on ONE photo (GPU): suit/office 0, soldier 7.1, evening 9.6, beach 10.6, black-and-white 12.2;
# passport 14.3, sunglasses 18.2. Calibrate again on more photos before trusting it.
FACE_CHANGE_PIXEL = 60
FACE_CHANGE_HINT = 13.0

# Automatic retry: a blank picture or a visible edge around the kept area -> try the next seed
AUTO_RETRY = True
MAX_RETRIES = 2
SEAM_LIMIT = 4.0              # extra edge strength along the kept boundary (measure.seam_score). Visible halos measured 5-7, clean joins 1-2
MAX_UPLOAD_PIXELS = 40_000_000

# Measuring what changed
CHANGE_THRESHOLD = 12         # a pixel counts as changed if any colour moved more than this (0-255)

EDIT_GPU = 0
PERCEPTION_DEVICE = "auto"

if ON_COLAB:
    OUTPUT_DIR = "/content/outputs"
elif os.path.isdir("/kaggle/working"):
    OUTPUT_DIR = "/kaggle/working/outputs"
else:
    OUTPUT_DIR = "outputs"
OUTPUT_DIR = os.environ.get("OUTPUT_DIR", OUTPUT_DIR)
# Face detector file. Empty = download it into OUTPUT_DIR on first use (230 KB). The offline folder sets a local path.
YUNET_PATH = os.environ.get("YUNET_PATH", "")


def perception_device():
    if PERCEPTION_DEVICE != "auto":
        return PERCEPTION_DEVICE
    import torch
    return "cuda:1" if torch.cuda.device_count() > 1 else "cuda:0"
