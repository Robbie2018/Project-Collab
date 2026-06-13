# blur

Automatically blurs the faces of people who haven't opted in to being recorded in others' videos. Built for the smart-glasses era: only people who consent (and would have to consent to record with their own glasses) stay visible.

## How it works

```
video in → detect faces → embed → match vs opted-in users → track → decide → blur → video out
```

The core privacy policy is **fail closed**: every detected face starts blurred, and a face is only unblurred after `clear_streak` consecutive confident matches (cosine similarity ≥ `match_threshold`) to the *same* opted-in user. Any flicker — low confidence, embedding failure, identity flip, detector miss — immediately re-blurs the track. False positives (an opted-in user getting blurred) are tolerated; false negatives (a stranger leaking through) are not.

## Quick start

### 1. Install

With [uv](https://docs.astral.sh/uv/) (recommended — installs the right Python for you):

```bash
uv sync --extra ml --extra dev   # everything: core + real face models + tests
```

That's the one command you need. Then prefix any `blur` command with `uv run`, e.g. `uv run blur ui`.

<details>
<summary>Lighter installs / plain pip</summary>

```bash
uv sync --extra dev              # core + tests only (numpy, opencv, pytest) — no real detection
pip install -e ".[ml,dev]"       # plain pip equivalent of the full install
```

The project pins Python 3.12 via `.python-version` (uv installs it automatically). Recent onnxruntime releases don't ship wheels for Python ≤3.10, so don't force an older interpreter.
</details>

The real face models are InsightFace's `buffalo_l` pack (RetinaFace detection + ArcFace 512-d embeddings, CPU ONNX). They're ~300 MB and **download automatically on first run** — the first enroll or process will pause for a minute while that happens.

### 2. Launch the web UI (easiest path)

```bash
uv run blur ui
```

Then open **http://localhost:7860** in your browser. Everything runs locally — the server binds to `localhost` only and nothing leaves your machine.

The UI is a single control panel. A typical first session:

1. **Drop some media in `testdata/`** — a few face photos (`.jpg`/`.png`, one face each) and a test video (`.mp4`/`.mov`). The UI automatically lists anything in `testdata/`. (Two sample selfies and a couple of clips ship in there already.)
2. **Enroll someone** (left panel → *Enroll someone*): type a name, click the face photo thumbnail(s) for that person, hit **Enroll**. They're now opted in. *(First enroll triggers the one-time model download.)*
3. **Process a video** (right panel → *Process a video*): pick a video, optionally drag the **match threshold** / **clear streak** sliders, leave **debug boxes** on to see what's happening, and hit **Run**.
4. **Watch the result** (right panel → *Runs*): a progress bar fills as frames process, then the original and processed videos appear side by side. The enrolled person stays visible; everyone else is pixelated. Debug boxes are red (blurred) / green (cleared).
5. **Experiment**: click a user's status pill to flip their opt-in, then re-run the same video to see them get blurred. Each run is saved to `ui_outputs/` with the parameters in its filename.

The **detector** dropdown switches between `insightface` (full recognition) and `opencv` (a no-recognition fallback that blurs *every* face — see below).

### 3. Or use the CLI

```bash
# Enroll opted-in users from face photos (one face per image)
uv run blur enroll alice testdata/alice1.jpg testdata/alice2.jpg

# Process a video: alice stays visible, everyone else is pixelated
uv run blur process testdata/party.mp4 party_blurred.mp4

# Debug view: boxes + labels (red = blurred, green = cleared)
uv run blur process testdata/party.mp4 out.mp4 --debug
```

## CLI reference

| Command | What it does |
|---|---|
| `blur ui [--port 7860]` | Launch the local web control panel |
| `blur enroll <user_id> <image...>` | Enroll a user from face photo(s); opted in by default (`--no-opt-in` to enroll blurred) |
| `blur process <in> <out>` | Blur a video. `--threshold F`, `--streak N`, `--debug`, `--detector {insightface,opencv}` |
| `blur optout <user_id>` | Flip a user to opted-out (their face goes back to blurred) |
| `blur users` | List enrolled users and their opt-in status |

All commands take `--db PATH` (default `blur_users.db`) to point at a specific user database.

Outputs are automatically re-encoded to browser-playable **H.264** (OpenCV writes a codec `<video>` tags can't play). This uses system `ffmpeg` if present, otherwise the copy bundled with `imageio-ffmpeg` — no setup needed.

**`--detector opencv`** is a detection-only fallback using OpenCV's bundled Haar cascade: no model download, no recognition, so **every detected face is blurred** (fail closed). Useful for a quick blur-everyone pass or environments where InsightFace isn't installed. It's frontal-face only and misses profiles — not the real product path.

## Module map

| Module | Role | ML? |
|---|---|---|
| `blur/detection.py` | InsightFace + OpenCV-Haar detectors behind a `FaceDetector` protocol | yes (only here) |
| `blur/matching.py` | cosine similarity vs opted-in embeddings | no |
| `blur/decision.py` | fail-closed streak state machine | no |
| `blur/tracking.py` | IoU track association; carries decisions across frames | no |
| `blur/blurring.py` | pixelation (mosaic — not Gaussian, which is partially invertible) | no |
| `blur/encode.py` | re-encode outputs to H.264 so browsers can play them | no |
| `blur/storage.py` | `UserStore` ABC; SQLite + in-memory impls (DynamoDB later) | no |
| `blur/pipeline.py` | orchestration + video I/O | no |
| `blur/webui.py` | local stdlib-only web control panel | no |
| `blur/synthetic.py` | synthetic fixture generator + `FakeDetector` for tests | no |

## Testing

```bash
uv run pytest                       # everything except ml-marked tests
uv run python scripts/run_tests.py  # fallback runner for envs without pytest
```

Strategy, by layer:

1. **Unit (no ML):** the decision state machine, tracker, storage, and blur math are pure and exhaustively tested — including the privacy-critical edges: embedding failure re-blurs, identity flips re-blur, vanished-then-reappeared tracks must re-earn their streak, opted-out users can never match.
2. **Synthetic fixtures:** `blur/synthetic.py` generates videos of procedurally drawn faces with ground-truth boxes/identities known by construction, plus a `FakeDetector` that replays ground truth with controllable noise and fault injection (detector misses, embedding failures). No real faces, fully regenerable in CI.
3. **End-to-end privacy metric:** integration tests run the full pipeline and verify, per ground-truth face region (via Laplacian-variance sharpness comparison):
   - **Leak rate** — non-opted-in regions left visible. Must be **0**. This is the regression gate.
   - **Over-blur rate** — opted-in regions blurred. Reported, tolerated (warmup frames + overlapping faces).
4. **Real-model threshold tuning:** `scripts/eval_threshold.py` runs against LFW (or any `person/images` directory) and prints FAR/TAR per threshold. Pick the lowest threshold with FAR = 0 plus margin; default is a conservative 0.45.

To sanity-check matching on two specific photos, `scripts/compare_faces.py` prints the cosine similarity between the faces in two images vs the threshold:

```bash
uv run python scripts/compare_faces.py testdata/mikey1.jpg testdata/mikey2.jpg
```

Known limitation: the guarantee covers *detected* faces. Detector recall on tiny/profile/occluded faces is measured separately with the real model — not provable from synthetic fixtures.

Field finding (first real-footage test, 2026-06): on a backlit, close-range, downward-tilted walking selfie, RetinaFace detected the subject in only 165/282 frames and best-match similarity vs clean selfie enrollment peaked at 0.27 (threshold 0.45) — the subject stayed blurred despite being enrolled. Same-person similarity across two clean selfies was 0.54. Conclusion: detector recall and enrollment/footage domain gap are the binding constraints, not matching accuracy. Fail-closed handled it correctly (over-blur, zero leaks). Representative footage (faces at 1–5 m, ambient light — i.e. what glasses actually see) is required for meaningful accuracy numbers, and enrollment should capture varied angles/lighting, Face ID-style.

## Demo without real faces

```bash
uv run python scripts/make_demo_video.py demo_in.mp4
```

This generates a synthetic clip — two enrolled users tracked and cleared, one stranger pixelated, zero leaks across 120 frames — runnable end to end without the ml extra or any real photos.

## Roadmap (beyond MVP)

Real-time on-device processing (quantized mobile models), presence-based candidate narrowing via BLE tokens instead of global 1:N matching, on-device embedding storage (embeddings are biometric data — GDPR Art. 9 / BIPA), liveness checks at enrollment, body/gait blurring, unconditional blurring of minors.
</content>
</invoke>
