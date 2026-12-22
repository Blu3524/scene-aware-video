# Scene-Aware Video

A Codex skill for matching generated dialogue to a reference video. Rebuild the shot, check the picture, then adjust how the voice travels through the scene.

A person calling from eight metres away should sound different in a field and in a stone hall. A lens zoom can make their face fill the frame while the microphone stays put. This skill treats **what the actor does** and **what the listener hears** as separate decisions.

![One voice heard across an open field and inside a reflective hall](examples/perspective.svg)

## Try it in Codex

Copy [`skills/scene-aware-video`](skills/scene-aware-video) into your Codex skills directory, usually `~/.codex/skills/`. Start a new session, attach an authorized reference clip, then try this prompt.

> Use $scene-aware-video to recreate this shot. Match the camera path and speech timing first. Compare the reference with the first take. Keep the voice recognizable as the speaker crosses the courtyard and enters the hall. Let me hear the original and revised mixes.

If you already have a generated video, provide it alongside the reference. For precise remixing, supply a dry WAV for each spoken line plus any music and effects you want to keep. A dry recording contains as little background noise and room echo as possible.

## Run the local demo

From a clone of this repository, use Python 3.10 or newer in a virtual environment.

```sh
python -m pip install -r skills/scene-aware-video/requirements.txt
python examples/demo.py runs/first
```

Play `runs/first/flat.mp4` and `runs/first/spatial.mp4` at the same volume. Both clips share the same picture. The orange source starts near the green listener, moves farther away, then stays at the same distance inside a hall. The first clip repeats the dry signal. In the second, listen for a quieter direct sound followed by a longer tail. The demo uses synthetic tones by default. To hear your own voice, provide a short dry recording lasting 0.2 to 2 seconds.

```sh
python examples/demo.py runs/voice --voice phrase.wav
```

Open `ab.json` in the output folder to inspect both comparisons. Each run writes a fresh folder. The demo runs locally without model weights, an account or an API key.

## What the skill does

| Stage | Output | What to check |
|---|---|---|
| Inspect | Timestamped frames, WAV and half-second level readings | Cuts, room boundaries, microphone position and changes in vocal effort |
| Recreate | Timed shot prompts, optional local ComfyUI video jobs | Match motion, lighting, dialogue beats and shot duration before tuning sound |
| Compare picture | Sampled luma SSIM, RGB differences, motion and timing flags | Review mismatched shots and lip sync manually |
| Compare sound | RMS and sample peaks in dBFS, integrated LUFS when available, spectral centroid, stereo balance and optional pitch | Check pauses, voice identity and room tails on aligned audio |
| Remix | Stereo WAV and an MP4 with the new soundtrack | Inspect movement, occlusion, room reflections, intelligibility and headroom |
| Learn | Small JSON regression model fitted to paired recordings | Confirm improvement on unseen takes and re-render them before using the correction |

[Read the shot and audio workflow](skills/scene-aware-video/references/workflow.md) · [Open the example scene](skills/scene-aware-video/references/example.json) · [Train and evaluate a gain model](skills/scene-aware-video/references/learning.md)

## Compare two videos

```sh
python skills/scene-aware-video/scripts/compare.py reference.mp4 candidate.mp4 report.json --step 0.25
```

Positive level differences mean the candidate is louder. Use `--dialogue` only when both inputs contain isolated solo speech. A silence mismatch can be a missing word, a timing error or a longer reverb tail. Check the sound before shifting the edit.

## Generate and render

Video generation needs a configured video generator. The included [ComfyUI adapter](skills/scene-aware-video/scripts/generate.py) accepts a reviewed local API workflow with its model and reference already configured. It previews a job by default. Only `--run` submits it. Check custom nodes and embedded workflow metadata before sharing a video. The repository includes no model weights, training footage or voice samples.

The renderer models a listening perspective from supplied distances, pan and obstruction curves. The agent interprets the footage and prepares the scene plan. Exact depth and physical sound pressure cannot be recovered from arbitrary video alone. Pitch and emotional delivery belong in the voice performance. Changing distance affects the acoustic mix. A video can directly support sight and hearing comparisons. Touch, taste and smell remain creative inferences.

## Validation

```sh
python -m unittest discover -s tests -v
```

The tests cover picture shifts, stereo phase, pitch, voice movement, occlusion, room tails, headroom, voice-to-bed balance, training and held-out evaluation. A local mock server tests the ComfyUI interface. The training test uses controlled signals and a known gain offset. Results on these fixtures do not predict performance on real dialogue. The learned parameters adjust mix gain only. The underlying video and speech generators keep their existing weights.
