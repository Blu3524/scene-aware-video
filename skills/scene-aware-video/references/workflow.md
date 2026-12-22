# From reference to a finished scene

Work from the skill folder. Paths in commands are examples. Give every output a fresh name. The renderer is intended for shots and short edits up to five minutes. For longer films, render by sequence and leave tail handles at boundaries.

## Describe the shot

Start from [example.json](example.json). Seconds are absolute within this edit, except path offsets. The dialogue filenames in the example point to the dry performances you supply. Compiling prompts needs no recording.

| Field | Meaning |
|---|---|
| `duration_s`, `listener` | Length of the picture and the listening perspective |
| `bed`, `bed_db` | Optional already balanced mono/stereo WAV with ambience, music, Foley and effects, at least edit length. Gain defaults to 0 dB. |
| `shots` | Contiguous shots covering the edit from zero, each with `start_s`, `end_s`, `picture`, `room`, `ambience` and optional `lines` |
| `speaker`, `text`, `delivery` | Speaker ID, verbatim words, direction for voice generation including stress and pauses |
| `at_s`, `until_s` | Window for one WAV. Trim unintended leading silence. Shorter files leave silence and reflections. An overlong performance needs retiming. |
| `wav`, `trim_db` | Dry mono WAV, or stereo folded down, inside the plan folder. Optional source trim from −60 to +18 dB. Leave at zero for matched performances. |
| `path` | Points `[seconds_since_line_start, source_to_mic_metres, pan, obstruction]`. Start at 0, increase time strictly. Pan runs from −1 left through 0 center to +1 right. Obstruction runs from 0 clear to 1 heavy. The last value holds. |

Distances are estimates unless supplied or measured. Record uncertainty in the shot notes. Two speakers can overlap using two lines and two files. Keep a continuous spoken phrase in one acoustic shot across an optical cut if its listening perspective stays fixed. Split a doorway transition at a pause and allow the old tail to decay into the new space. For narration, mix a separate fixed-perspective track into the bed. Balance the bed by ear before combining.

| Room key | Suggested space | First return | Synthetic decay | Send |
|---|---|---:|---:|---:|
| outdoor | open ground, sparse reflection | 33 ms | 0.15 s | −32 dB |
| street | opposing façades | 38 ms | 0.52 s | −19 dB |
| room | furnished interior | 9 ms | 0.43 s | −13 dB |
| hall | large reflective hall | 27 ms | 1.85 s | −10 dB |

These are artistic starting values. A small bare tiled room can ring longer than a carpeted auditorium. Change presets in `scene.py` for a known room or use a measured impulse response in a DAW. The script uses a softened direct loss of 4.5 dB per distance doubling beyond 1 m, capped at 18 dB to preserve clarity. The reflected path falls more slowly. Distance and obstruction attenuate upper frequencies. Constant-power pan moves direct sound, stereo reflections continue through pauses, and a single global attenuation protects the sample peak. The script preserves source pitch and cue timing. It does not simulate propagation delay or physically model geometry.

## Generate the picture

```sh
python scripts/media.py inspect reference.mp4 samples --step 0.5
python scripts/scene.py prompt plan.json prompts.json
```

To locate copies of the **same recording** in a track, run `python scripts/locate.py samples/reference.wav cue.wav`. The suggested `at_s` values refer to the beginning of the file, including its leading silence. Verify peaks against the picture. Correlation is unreliable if the actor recorded a different take, the cue was stretched, the track contains music or a strong echo dominates. Reverb tails can trigger `alignment_review` even with correct speech timing. Check the waveform before moving a cue.

Use a compatible video tool with the compiled shot directions and the actual reference. Keep the initial take for comparison. For a local ComfyUI installation, export a trusted **API-format video workflow**. Set its reference video or frames, seed, resolution, duration, model and output node in ComfyUI. Verify that the graph only reads approved files and that custom nodes have no undesired effects. Use the ID of the positive text input node. Node 6 below is just an example.

```sh
python scripts/generate.py prompts.json workflow-api.json job.json --shot 1 --node 6
python scripts/generate.py prompts.json workflow-api.json clip.mp4 --shot 1 --node 6 --run
```

Review the dry run first. Keep inputs unchanged for the run. Each invocation with `--run` submits one local job. A timeout can leave work running. Inspect the queue before retrying. Match the file extension to the graph's video output. Repeat for other shots. Assemble them in the editor on the same timeline. Workflows with multiple text encoders or separate audio generation may need additional manual routing. See [ComfyUI server routes](https://docs.comfy.org/development/comfyui-server/comms_routes).

## Deliver the mix

```sh
python scripts/compare.py reference.mp4 baseline.mp4 baseline.json --step 0.25
python scripts/scene.py render plan.json mix.wav
python scripts/media.py mux picture.mp4 mix.wav finished.mp4
python scripts/compare.py reference.mp4 finished.mp4 final.json --step 0.25
```

The mix is stereo PCM at 48 kHz. The muxer replaces **all original audio** and outputs one video and one AAC stream. Retain anything wanted in the bed. Add picture handles or revise the edit if tail trimming or silence padding would hide an error. Work on copies and keep the originals. FFmpeg 5.1+ should include AAC, libx264 and the ebur128 filter for integrated loudness. Set `FFMPEG` to a trusted executable if needed.

When the plan has a bed, `render` prints a `balance` entry for each line. `voice_to_bed_db` is the level of the placed voice over the bed between 300 and 4000 Hz, averaged while the dry take is speaking. It is null when the bed is absent or silent there. Lines below the margin also print a warning. The mix is still written. The default margin of 3 dB is a starting value for review by ear, not an intelligibility standard. Change it with `--voice-margin`. Other speakers and speech left in the bed are not detected.

## What to fix first

| Observation | Next revision |
|---|---|
| Zoom narrows framing at constant mic position | Hold direct level and reflections steady. |
| Speaker approaches but remains flat | Check the path and any downstream loudness leveling. |
| `render` warns that a line is close to or below the bed | Listen first. Lower `bed_db` or move the listening perspective closer. Do not raise single lines with `trim_db`. |
| Distant speech sounds pasted on | Check high frequencies, obstruction, pan, room send and ambient continuity. |
| Same pitch contour through a question, answer and shout | Regenerate timing and effort per phrase while preserving the speaker and lexical tones. |
| A hall sounds like outdoors | Compare phrase-ending tails against the bed. Change reflections before raising dialogue gain. |
| Same frames score well but lips lead syllables | Inspect onset and consonants at frame level, then retime. |

Useful background on [direct and ambient sound](https://www.shure.com/en-US/docs/education/microphone-techniques-for-recording) and [FFmpeg loudness metering](https://ffmpeg.org/ffmpeg-filters.html#ebur128-1).
