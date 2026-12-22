---
name: scene-aware-video
description: "Generate or revise a video from a reference clip or storyboard when dialogue should follow performance, distance, movement, occlusion and acoustics. Rebuild a matched first take, compare picture before sound, and optionally learn bounded gain corrections from aligned recordings."
---

# Scene-Aware Video

Work in the user's language. Keep reference, baseline, revisions and results separate. Commands below are relative to this skill directory. Use Python 3.10+ and the packages in `requirements.txt` for local processing. Put generated files in a new project folder. Use only trusted local media and workflows.

## 1. Establish what the audience hears

- When given a clip, inspect it before writing prompts. Run `python scripts/media.py inspect REF.mp4 samples --step 0.5`. Open representative JPEGs using timestamps in `report.json`, review the original in motion and listen to `reference.wav` if audio is available. Check both sides of cuts, entrances, consonants, pauses and tails. Mark unseen or unheard evidence as uncertain. Shorten sampling near events. Without a clip, work from the brief and label assumed staging.
- Map each shot to a time range, location, surface materials, open or enclosed boundaries, weather, background, motion, eyelines and dialogue. Decide where the listener is. In a camera-perspective shot follow the physical microphone. An optical zoom, crop or cut to a close-up alone does not move it. A lavalier, narration or subjective listening perspective can stay close.
- Separate **acting** from **transmission**. Infer intended addressee, effort, rhythm, pauses, pitch contour and emotional change from performance and transcript. Preserve identity, language, lexical tones and lip beats. A shout across a courtyard may start louder at the mouth yet arrive distant. Never pitch-shift a voice merely because it is farther away. Use softer direct sound, changing room returns and obstruction instead.
- For a five-sense review, measure visible and audible evidence. Describe touch, smell and taste only as inferred cues when relevant, such as wet cloth movement or a reaction to steam. Do not invent sensor readings or score these as ground truth.

## 2. Generate a matched baseline

Copy [the example plan](references/example.json) into the project, replace all example content and follow [scene fields and commands](references/workflow.md). Compile it with `python scripts/scene.py prompt PLAN.json prompts.json`.

1. When matching a supplied reference, first aim for the same timeline, framing, motion, lighting, room boundaries, speech beats and performance. Preserve source aspect ratio, frame rate, shot length and seed where supported. Use the original clip or selected frames as conditioning only when authorized. Record the generator, settings and deviations. Never substitute the original file as a generated take or claim that similarity proves identity.
2. Invoke the user's configured video generator per shot, passing the reference, picture, listener, exact lines, delivery and sound cues supported by that tool. For local ComfyUI use the audited workflow route in the guide. Check transitions and trim to the planned edit. Keep a dry voice stem for each line and a separate ambience/effects bed when possible. If output is silent, obtain timed performances via an available voice generator or provided recordings. Avoid sending private references to external services without permission.
3. If no generator is available, deliver the executable plan and prompts, stating which input or engine is missing. If there is already a candidate, evaluate or remix it directly. A mixed soundtrack alone cannot be treated as an isolated voice. Preserve the original and request stems or regenerate the performance when needed.

## 3. Compare, correct and recheck

Run `python scripts/compare.py REF.mp4 TAKE.mp4 report.json --step 0.25`. Use `--dialogue` only for isolated solo speech. Review the report in order.

1. Inspect the worst picture intervals, cuts, face motion and lip sync, aspect ratio, motion and color. Resolve offsets and recuts before interpreting paired audio. SSIM on sampled frames cannot verify identity or full lip sync.
2. Check interval RMS, sample peaks, integrated LUFS where available, spectral centroid, stereo balance, pauses and voiced F0. The signed difference is candidate minus reference. Digital dBFS does not measure sound pressure in the room. Correct a wrong performance at the voice-generation stage. Correct acoustic perspective in the mix. Never normalize each line independently.
3. Render and mux using the guide. Keep background, effects and music separate from moving voices. Check each line in the printed `balance` and resolve voices buried under the bed. Compare again after encoding. Review the loudest and quietest lines and room tails on headphones and small speakers where possible. Report what was actually measured, any listening checks done and any remaining uncertainty.
4. For repeated training requests follow [learning and validation](references/learning.md). Train only on aligned, matched stems with held-out takes. Keep the better version and stop when the user's acceptance criteria are met or a revision fails to improve them. Do not spend further paid generations without scope. Return the playable result if available, a short before/after table, revised plan and any validated model. Distinguish prompt iteration, fitting the gain model and updating a generator's weights.
