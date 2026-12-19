"""Repository paths used by the tests and tools (each overridable by an environment variable)."""
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
PYTHON = os.path.join(REPO, "python")
# PyTorch reference implementation (scripts/fetch-reference.sh)
GIMM = os.environ.get("GIMM_VFI_DIR", os.path.join(REPO, "third_party", "GIMM-VFI"))
# which model to test: a checkpoint name from scripts/fetch-weights.sh (F or R variant from the name)
MODEL = os.environ.get("GIMM_MODEL", "gimmvfi_f_arb_lpips")
CKPT = os.environ.get("GIMM_CKPT", os.path.join(REPO, "weights", "download", f"{MODEL}.pt"))
# converted MLX weights (scripts/fetch-weights.sh)
WEIGHTS = os.environ.get("FRAMEBOX_WEIGHTS", os.path.join(REPO, "weights", f"{MODEL}.safetensors"))
# three consecutive frames f01.png, f02.png, f03.png (scripts/make-test-data.sh)
FRAMES = os.environ.get("FRAMEBOX_TEST_FRAMES", os.path.join(REPO, "test-data", "frames"))
# reference tensors for the Swift port (export_fixtures.py)
FIXTURES = os.environ.get("FRAMEBOX_FIXTURES", os.path.join(REPO, "Fixtures", MODEL))

if PYTHON not in sys.path:
    sys.path.insert(0, PYTHON)
