# Visenlo — notes for agents

Local face-swap studio: Gradio UI in `app.py`, engine in `visenlo/`, helper
scripts in `scripts/`. `README.md` is the user documentation.

## Verify a change

```bash
.venv/bin/python -m pytest tests -q        # ~2 s, no model weights needed
.venv/bin/python scripts/selfcheck.py      # synthetic engine checks
(cd scripts && ../.venv/bin/python -m unittest test_app_setup test_distribution test_launcher test_model_setup)
```

Use the project's `.venv` (Python 3.12); the system `python3` has none of the
dependencies.

## Try the studio without touching the user's data

The app writes results to `outputs/` beside the models folder and rewrites the
`last` preset in `~/.config/visenlo` after every run. For a throwaway run,
point both elsewhere (a symlink keeps the real weights):

```bash
mkdir -p /tmp/visenlo-e2e/config && ln -s "$PWD/models" /tmp/visenlo-e2e/models
VISENLO_MODELS=/tmp/visenlo-e2e/models VISENLO_CONFIG_DIR=/tmp/visenlo-e2e/config \
  .venv/bin/python app.py --port 7873 --no-browser
```

Results then land in `/tmp/visenlo-e2e/outputs`. Named endpoints (`/run_swap`,
`/check_references`, `/history`, …) can be driven with `gradio_client`;
`testdata/public/cases/` has public fixture photos.

## Conventions

- Studio settings and their on-screen labels live in `visenlo/presets.py`
  (`SETTING_KEYS` order is the positional order of the Fine-tune inputs in
  `app.py`; append new settings at the end).
- UI handlers are plain functions in `app.py`, tested directly in `tests/`
  with the pipeline patched out; `build_ui()` wiring is checked through
  `ui.config`.
- Gradio renders a hidden copy of every tab button, and a gallery with fewer
  images than `columns` stretches them (the `vs-thumbs` class in `app.css`
  keeps thumbnails small).
- Model weights are never downloaded implicitly; setup goes through the
  licensed flow in the Model setup panel / `scripts/download_models.py`.
