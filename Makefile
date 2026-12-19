# Framebox: video frame interpolation / slow motion with GIMM-VFI on MLX.
# `make help` lists the targets.

# The models the app ships (LPIPS fine-tunes): F = FlowFormer motion, R = RAFT motion
MODELS    := gimmvfi_f_arb_lpips gimmvfi_r_arb_lpips
ALL_WEIGHTS := $(MODELS:%=weights/%.safetensors)
REFERENCE := third_party/GIMM-VFI/src
FRAMES    := test-data/frames/f03.png
XCODEBUILD := xcodebuild build -destination 'platform=macOS,arch=arm64' -configuration Release \
              -derivedDataPath .dd -clonedSourcePackagesDirPath .spm -skipPackagePluginValidation
CLI       := .dd/Build/Products/Release/gimm-cli
PY        := python/.venv/bin/python
TESTS_F   := test_ops test_kernels test_twins test_flowformer test_gimm   # FlowFormer stages too
TESTS_R   := test_gimm

.DEFAULT_GOAL := app
.PHONY: help app run cli icon icon-scene weights reconvert reference test-data test-python fixtures verify bench clean distclean

help:
	@echo "Build"
	@echo "  make app          build dist/Framebox.app (fetches + converts the weights if needed)"
	@echo "  make run          build and open the app"
	@echo "  make cli          build gimm-cli (render/verify/bench from the command line)"
	@echo "  make icon         re-render assets/icon.blend and rebuild assets/AppIcon.icns (needs Blender)"
	@echo "  make icon-scene SCALENCROP=path/to/scalencrop   rebuild assets/icon.blend from scripts/icon-scene.py"
	@echo "Weights"
	@echo "  make weights      download both models' HuggingFace checkpoints and convert them to weights/*.safetensors"
	@echo "  make reconvert    re-run only the conversion (e.g. after changing python/gimm_mlx/convert.py)"
	@echo "Testing"
	@echo "  make reference    set up the PyTorch reference (GIMM-VFI + checkpoints + dev Python deps)"
	@echo "  make test-data VIDEO=clip.mov [START=1.0]   extract 3 test frames from a video"
	@echo "  make test-python  Python MLX port vs PyTorch, stage by stage (needs reference + test-data)"
	@echo "  make fixtures     export Python MLX reference tensors for the Swift port (needs test-data)"
	@echo "  make verify       Swift port vs Python MLX port, stage by stage, plus timing"
	@echo "  make bench        Swift per-stage timing on the 2K fixture"
	@echo "Cleanup"
	@echo "  make clean        remove build outputs (.dd, .build, dist)"
	@echo "  make distclean    also remove weights, reference, Python env, fixtures and test data"

# --- build -------------------------------------------------------------------------------

app: $(ALL_WEIGHTS)
	./scripts/build-app.sh

run: app
	open dist/Framebox.app

cli:
	$(XCODEBUILD) -scheme gimm-cli | grep -E "error:|BUILD (SUCCEEDED|FAILED)"

# --- app icon (assets/ is committed; these only rerun when the design changes) ------------

BLENDER ?= /Applications/Blender.app/Contents/MacOS/Blender

icon:
	./scripts/render-icon.sh
	./scripts/generate-app-icon.sh

icon-scene:
	@test -n "$(SCALENCROP)" || { echo "usage: make icon-scene SCALENCROP=path/to/scalencrop"; exit 1; }
	$(BLENDER) -b "$(SCALENCROP)/assets/icon.blend" --python scripts/icon-scene.py -- assets/icon.blend | grep -E "saved|Error"

# --- weights -----------------------------------------------------------------------------

weights: $(ALL_WEIGHTS)

weights/%.safetensors:
	./scripts/fetch-weights.sh $*

reconvert:
	./scripts/python-env.sh
	@for m in $(MODELS); do \
		test -f weights/download/$$m.pt || { echo "No checkpoint $$m yet: run make weights"; exit 1; }; \
		(cd python && .venv/bin/python -m gimm_mlx.convert ../weights/download/$$m.pt ../weights/$$m.safetensors) || exit 1; done

# --- testing -----------------------------------------------------------------------------

reference: $(REFERENCE)

$(REFERENCE):
	./scripts/fetch-reference.sh

test-data:
	@test -n "$(VIDEO)" || { echo "usage: make test-data VIDEO=clip.mov [START=seconds]"; exit 1; }
	./scripts/make-test-data.sh "$(VIDEO)" $(START)

$(FRAMES):
	@echo "No test frames: run make test-data VIDEO=clip.mov"; exit 1

test-python: $(REFERENCE) $(ALL_WEIGHTS) $(FRAMES)
	@cd python/gimm_mlx/tests && for m in $(MODELS); do \
		case $$m in *_r_*) tests="$(TESTS_R)";; *) tests="$(TESTS_F)";; esac; \
		for t in $$tests; do echo "== $$m: $$t"; \
		GIMM_MODEL=$$m ../../.venv/bin/python $$t.py 2>&1 | grep -E "^(ok|FAIL)|ALL|FAILED" || exit 1; done; done

fixtures: $(ALL_WEIGHTS) $(FRAMES)
	./scripts/python-env.sh dev
	cd python/gimm_mlx/tests && for m in $(MODELS); do GIMM_MODEL=$$m ../../.venv/bin/python export_fixtures.py || exit 1; done

verify: $(ALL_WEIGHTS) $(FRAMES)
	./scripts/python-env.sh dev
	./scripts/verify-swift.sh $(MODELS)

bench: cli
	@for m in $(MODELS); do test -f Fixtures/$$m/real.safetensors || { echo "No fixtures: run make fixtures"; exit 1; }; \
		echo "== $$m"; $(CLI) bench Fixtures/$$m weights/$$m.safetensors || exit 1; done

# --- cleanup -----------------------------------------------------------------------------

clean:
	rm -rf .dd .build dist

distclean: clean
	rm -rf .spm weights third_party python/.venv Fixtures test-data
