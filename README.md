# blur

Automatically blurs the faces of people who haven't opted in to being recorded in others' videos. Built for the smart-glasses era: only people who consent (and would have to consent to record with their own glasses) stay visible.

## How it works

```
video in → detect faces → embed → match vs opted-in users → track → decide → blur → video out
```

The core privacy policy is **fail closed**: every detected face starts blurred, and a face is only unblurred after `clear_streak` consecutive confident matches (cosine similarity ≥ `match_threshold`) to the *same* opted-in user. Any flicker — low confidence, embedding failure, identity flip, detector miss — immediately re-blurs the track. False positives (an opted-in user getting blurred) are tolerated; false negatives (a stranger leaking through) are not.

## Install

With [uv](https://docs.astral.sh/uv/) (recommended):

```bash
uv sync --extra dev            # core + tests (numpy, opencv, pytest)
uv sync --extra ml --extra dev # + insightface/onnxruntime for real detection
```

The project pins Python 3.12 via `.python-version` (uv installs it automatically). Recent onnxruntime releases don't ship wheels for Python ≤3.10, so don't force an older interpreter.

Then prefix commands with `uv run`, e.g. `uv run pytest`, `uv run blur process in.mp4 out.mp4`.

Plain pip also works:

```bash
pip install -e ".[ml,dev]"
```

The ML stack is InsightFace's `buffalo_l` pack (RetinaFace detection + ArcFace 512-d embeddings, CPU ONNX). Models (~300 MB) download automatically on first run.

## Usage

```bash
# Enroll opted-in users from face photos (one face per image)
blur enroll alice alice1.jpg alice2.jpg alice3.jpg

# Process a video: alice stays visible, everyone else is pixelated
blur process party.mp4 party_blurred.mp4

# Debug view: boxes + labels (red = blurred, green = cleared)
blur process party.mp4 out.mp4 --debug

# Opt someone out (their face goes back to being blurred)
blur optout alice

# List enrolled users
blur users

# Or do all of the above from a local web UI (toggle opt-ins, tweak
# threshold/streak sliders, run videos, compare original vs processed)
blur ui          # → http://localhost:7860
```

## Module map

| Module | Role | ML? |
|---|---|---|
| `blur/detection.py` | InsightFace wrapper behind a `FaceDetector` protocol | yes (only here) |
| `blur/matching.py` | cosine similarity vs opted-in embeddings | no |
| `blur/decision.py` | fail-closed streak state machine | no |
| `blur/tracking.py` | IoU track association; carries decisions across frames | no |
| `blur/blurring.py` | pixelation (mosaic — not Gaussian, which is partially invertible) | no |
| `blur/storage.py` | `UserStore` ABC; SQLite + in-memory impls (DynamoDB later) | no |
| `blur/pipeline.py` | orchestration + video I/O | no |
| `blur/synthetic.py` | synthetic fixture generator + `FakeDetector` for tests | no |

## Testing

```bash
pytest                       # everything except ml-marked tests
python scripts/run_tests.py  # fallback runner for envs without pytest
```

Strategy, by layer:

1. **Unit (no ML):** the decision state machine, tracker, storage, and blur math are pure and exhaustively tested — including the privacy-critical edges: embedding failure re-blurs, identity flips re-blur, vanished-then-reappeared tracks must re-earn their streak, opted-out users can never match.
2. **Synthetic fixtures:** `blur/synthetic.py` generates videos of procedurally drawn faces with ground-truth boxes/identities known by construction, plus a `FakeDetector` that replays ground truth with controllable noise and fault injection (detector misses, embedding failures). No real faces, fully regenerable in CI.
3. **End-to-end privacy metric:** integration tests run the full pipeline and verify, per ground-truth face region (via Laplacian-variance sharpness comparison):
   - **Leak rate** — non-opted-in regions left visible. Must be **0**. This is the regression gate.
   - **Over-blur rate** — opted-in regions blurred. Reported, tolerated (warmup frames + overlapping faces).
4. **Real-model threshold tuning:** `scripts/eval_threshold.py` runs against LFW (or any `person/images` directory) and prints FAR/TAR per threshold. Pick the lowest threshold with FAR = 0 plus margin; default is a conservative 0.45.

Known limitation: the guarantee covers *detected* faces. Detector recall on tiny/profile/occluded faces is measured separately with the real model — not provable from synthetic fixtures.

Field finding (first real-footage test, 2026-06): on a backlit, close-range, downward-tilted walking selfie, RetinaFace detected the subject in only 165/282 frames and best-match similarity vs clean selfie enrollment peaked at 0.27 (threshold 0.45) — the subject stayed blurred despite being enrolled. Same-person similarity across two clean selfies was 0.54. Conclusion: detector recall and enrollment/footage domain gap are the binding constraints, not matching accuracy. Fail-closed handled it correctly (over-blur, zero leaks). Representative footage (faces at 1–5 m, ambient light — i.e. what glasses actually see) is required for meaningful accuracy numbers, and enrollment should capture varied angles/lighting, Face ID-style.

## Demo without real faces

```bash
python scripts/make_demo_video.py demo_in.mp4
```

`demo_in.mp4` / `demo_out.mp4` and `demo_frame_*.png` in this repo show the synthetic demo: two enrolled users tracked and cleared, one stranger pixelated, zero leaks across 120 frames.

## Roadmap (beyond MVP)

Real-time on-device processing (quantized mobile models), presence-based candidate narrowing via BLE tokens instead of global 1:N matching, on-device embedding storage (embeddings are biometric data — GDPR Art. 9 / BIPA), liveness checks at enrollment, body/gait blurring, unconditional blurring of minors.
