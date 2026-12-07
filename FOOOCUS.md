# Reactor X in Fooocus

Enable **Reactor X Face Swap** below the generation controls. The panel calls
the bundled `reactorx` engine directly; it does not start `app.py`, a second
server, or the standalone virtual environment.

Upload one to four references **of the same person**, choose the source and
target face indices (left to right, starting at zero), then generate normally.
If every reference slot is empty, the existing character-conditioning system's
best frontal RGB reference is used when available. Multiple references build
one identity; they are not separate people assigned to different targets.

The panel exposes the standalone app's models, 256/512/1024/2048 pixel boost,
Best likeness/Manual modes, gender matching, mouth modes, target color matching,
sharpening, XSeg occlusion protection and guarded CodeFormer restoration. It
also exposes the engine's reference-quality gate, detector resolutions and
restoration identity guard. BiSeNet parsing loads automatically when installed.
Plain inswapper in Best likeness compares 128/256/512px candidates and finishing
profiles. An explicit boost always wins. Boost changes the aligned face crop,
not the output image dimensions.

Use **Swap uploaded images (no generation)** for one or many existing targets
with the same settings. Completed images appear progressively in the gallery
and are saved through Fooocus's normal image logger. Failed batch items are
reported and skipped. Generation failures retain the original generated image
and record the failure in the progress report and image log.

Generation, enhancement and fast-upscale paths apply the engine before saving.
Generation logs include the pipeline outcome and settings, without reference
image arrays. There is no duplicate save to the standalone outputs directory.
Stop/Skip is checked between inference stages and individual pixel-boost tiles;
an ONNX call already running must finish before cancellation takes effect.

## Models and dependencies

The default model root is `extensions/ReactorX/models`; `REACTORX_MODELS` can
override it. The added model files are reused in place. No model is downloaded
by the Fooocus bridge. The panel's model checker reports missing files.

- `insightface/models/buffalo_l/{det_10g,2d106det,1k3d68,genderage,w600k_r50}.onnx`
- `inswapper_128.onnx` or `reswapper_256.onnx`, according to the selected model
- `bisenet_resnet_34.onnx` for face parsing
- `xseg_1.onnx` for occlusion masking
- `codeformer.onnx` (or `restoration/codeformer.onnx`) for restoration

Use the **Fooocus environment**. Its existing Gradio 3.41.2 is supported; do not
install the standalone `requirements.txt` into it, because that upgrades Gradio.
The current environment already provides the tested engine dependencies:
NumPy, OpenCV, Pillow, scikit-image, insightface, onnx and onnxruntime. A GPU
installation requires a compatible ONNX Runtime CUDA provider; the engine also
supports CPU fallback. The bundled standalone launchers remain usable separately.

Generation and uploaded-image processing share a lock so they cannot compete
for GPU memory. Fooocus models are offloaded before swapping. By default the
swap models are released after each image; disabling that option reuses them
within the job. They are always released at job completion.

## Verification

From the Fooocus root:

```sh
MPLCONFIGDIR=/tmp/reactorx-mpl fooocus_env/bin/python -m unittest discover -s tests -p test_reactorx_integration.py -v
MPLCONFIGDIR=/tmp/reactorx-mpl fooocus_env/bin/python extensions/ReactorX/scripts/selfcheck.py
```

The previous V4 extension was moved out of `extensions` into
`scratch/Reactorv4-retired-20260913` for recovery. Active Fooocus code and
benchmark callers now use Reactor X. Existing unrelated workspace edits,
model weights and the separate `~/Data/ReactorX` app were retained.

Restart Fooocus after updating these files so the worker and UI reload together.

### Verified in this workspace

- Nine integration tests and the bundled engine self-check passed.
- The full Fooocus UI built with 391 components and the 23 settings reached
  `AsyncTask` in the correct order.
- A real explicit 256px swap preserved the unselected half of a two-person
  image exactly, including the other face. CodeFormer was rejected when its
  result reduced reference similarity.
- A real request through the live Fooocus Gradio API completed Best likeness
  processing and saved the image and report through Fooocus's logger.
- A two-image API batch completed using `reswapper_256.onnx` with model reuse.

These inference checks used ONNX Runtime 1.18.1 on CPU. This restricted session
did not expose the NVIDIA driver or a browser. GPU diffusion followed by swapping
and visual browser inspection remain unverified; the temporary API test server
used a paused diffusion worker. No dependency or GPU-driver changes were made.
