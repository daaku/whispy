# whispy

A daemon process that works using
[`pw-record`](https://docs.pipewire.org/page_man_pw-cat_1.html),
[`wtype`](https://github.com/atx/wtype) (with `wl-copy` for browsers) and
[Parakeet](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) running through
[OpenVINO](https://docs.openvino.ai) to provide speech-to-text/dictation for
Linux/Wayland. Command mode uses
[Silero VAD](https://github.com/snakers4/silero-vad), in pure Go, to end a
recording when speech stops, then runs the command it heard.

## Setup

Grab the OpenVINO IR models and vocabulary (around 1.2GB) from
[huggingface](https://huggingface.co/FluidInference/parakeet-tdt-0.6b-v3-ov):

```
dir=~/.cache/whispy/parakeet-v3
base=https://huggingface.co/FluidInference/parakeet-tdt-0.6b-v3-ov/resolve/main
mkdir -p "$dir"
for f in parakeet_melspectogram parakeet_encoder parakeet_decoder parakeet_joint
do
  curl -fL -o "$dir/$f.xml" "$base/$f.xml"
  curl -fL -o "$dir/$f.bin" "$base/$f.bin"
done
curl -fL -o "$dir/parakeet_vocab.json" "$base/parakeet_vocab.json"
```

Search mode also needs the Silero VAD model:

```
curl -fL -o ~/.cache/whispy/silero_vad.onnx \
  https://huggingface.co/istupakov/silero-vad-onnx/resolve/main/silero_vad_op18_ifless.onnx
```

## Sway Setup

Once you've built and installed the binary and the models, add something like
this to your config:

```
exec whispy
bindsym $mod+grave exec 'pkill -USR2 whispy'
bindsym $mod+shift+grave exec 'pkill -USR1 whispy'
```

That sets up mod+grave as your toggle and mod+shift+grave as command mode.
Pressing command mode again while it is listening does nothing; it ends on its
own once you stop speaking.

## Hyprland Setup

Whispy finds the focused window with `hyprctl`, so start it from your Hyprland
config where the session's environment is set:

```
exec-once = whispy
bind = $mainMod, grave, exec, pkill -USR2 whispy
bind = $mainMod SHIFT, grave, exec, pkill -USR1 whispy
```

The keys do the same as in the sway setup above.

## Notes

- `-device` picks the OpenVINO device for the encoder, decoder and joint
  network: `CPU` (default), `GPU`, `NPU` or `AUTO`.
- `-decoder-device` picks the device for the decoder and joint networks,
  which run once per token and once per frame. It defaults to `-device`, but
  they are small and latency bound, so the encoder is usually the only part
  worth handing to an accelerator.
- `-preproc-device` picks the device for the mel spectrogram model, `CPU` by
  default. It is a small amount of arithmetic on a large buffer (15 seconds of
  16 kHz audio in, `1x128x1501` out), so the CPU is the natural home for it,
  and moving it to an accelerator would add two more transfers per chunk for
  no compute win. The v2 export also has a dynamic input there, which the NPU
  rejects. The option exists to measure the difference.
- `-properties KEY=VALUE,...` passes extra OpenVINO compile properties.
  `CACHE_DIR` defaults to `~/.cache/whispy/openvino` for the models on a
  device other than the CPU, so a model compiled for the NPU or GPU is
  compiled once and read back on the next start; `CACHE_DIR=` turns the cache
  off. The CPU is left out because it compiles quickly and its cache holds the
  weights in full, 1.2GB for the encoder.
- `-durations-first` says the joint network's logits put the duration bins
  before the token head. The Parakeet exports put the tokens first, which is
  the default; a model exported the other way would have its duration bins
  decoded as tokens, and the flag is what makes such an export work.
- `-replacer` points at a two column CSV of transcript replacements. The file
  is optional, and defaults to `~/.config/whispy/replacer.csv`.
- Transcription goes through a small cleanup pipeline: the `-replacer` CSV
  first, then numbers written as words become digits (`twenty three` becomes
  `23`), a spoken multiplier gets its x (`hundred x` becomes `100x`), and clock
  times get their colon (`11 30 pm` becomes `11:30pm`).
- Command mode runs the transcript as a command: it matches a table of
  patterns and runs the action. A transcript that matches no pattern does
  nothing at all, so speech that was only speech never leaves the machine: the
  only rule that searches is `search for ...`. Matching ignores case,
  apostrophes and a trailing full stop, and drops the polite framing around a
  command, so "could you please mute speakers, thanks" is the same as "mute
  speakers".

  | what you say | what runs |
  | --- | --- |
  | whats the weather like today | `xdg-open` the Dubai AccuWeather page |
  | set volume to max | `noctalia msg volume-set 100` |
  | mute speakers | `noctalia msg volume-mute` |
  | unmute speakers, toggle mute | `noctalia msg volume-mute` (it is a toggle) |
  | reduce volume by 20% | `noctalia msg volume-down 20` |
  | increase volume by 20% | `noctalia msg volume-up 20` |
  | set volume to 50% | `noctalia msg volume-set 50` |
  | set alarm in 15 minutes | `snoozer --in=15m` |
  | set an alarm at 11am | `snoozer --at=11am` |
  | set timer in 1 hour | `snoozer --in=1h` |
  | remind me at 3:20 to leave for school | `snoozer --at=3:20pm --label=leave for school` |
  | search for marvel movies | `xdg-open` a DuckDuckGo search for `marvel movies` |

  A percentage can also be said as "20 percent", and lands on the end of the dial
  when it is out of range: "set volume to 200 percent" is 100. An alarm takes a
  duration in minutes or hours, or a clock time, and the "to ..." part becomes
  its label.
  Setting one shows snoozer's confirmation, `Alarm set for Wed 03:04pm: go for
  a walk`, as a desktop notification. A clock time without am or pm is the next
  time the clock shows it, so at 1pm "at 3:20" is 3:20pm and at 1am it is
  3:20am; `at 15:20` says which one it means itself. `-print-text` prints the
  transcript and, when a rule matched, the action that ran, which is how to see
  which rule matched. Say `search for marvel movies` to search the web; nothing
  else opens a browser.
  The rules are one line each in `command/command.go`.
- The VAD is pure Go and does not go through OpenVINO. On amd64 it uses a
  `simd/archsimd` kernel when built with `GOEXPERIMENT=simd` (the PKGBUILD
  exports it) and a scalar kernel otherwise, and the package's own benchmark
  reports which one the build picked up:

  ```
  go test -run '^$' -bench BenchmarkSpeechProb -benchtime 3s ./silero/
  GOEXPERIMENT=simd go test -run '^$' -bench BenchmarkSpeechProb -benchtime 3s ./silero/
  ```
- `-transcribe FILE` transcribes a 16 kHz mono WAV (or the AU written by
  `-keep-audio`) and exits, without needing a VAD model or a compositor:

  ```
  whispy -transcribe parakeet/testdata/jfk.wav -print-time -device CPU
  whispy -transcribe parakeet/testdata/jfk.wav -print-time -device NPU
  ```

  That is the way to check a model installation and compare devices on
  identical audio: the text should come out the same for `CPU` and `NPU`. The
  file is transcribed twice and only the second run is timed, since the first
  pays for lazily initialized kernels, buffers and threads.
- `-debug-log` keeps every capture, so a transcript that looks wrong can be
  listened to later. It is off by default. Each capture becomes a 16 bit mono
  WAV named after the time it ended, plus one line in `captures.tsv` with the
  audio file, whether it was a command or dictation, and the text it produced:

  ```
  dir=${XDG_CACHE_HOME:-$HOME/.cache}/whispy/debug
  less "$dir/captures.tsv"
  mpv "$dir/2026-02-07T14-04-05.512.wav"
  ```

  The newest 200 captures are kept and the rest are deleted as they arrive,
  because a second of audio is about 32KB and the daemon lives for a long time.
  Everything in that directory is disposable, and none of it is readable by
  anyone but you. `-keep-audio` is the lighter version of the same idea: it
  writes only the last capture, to
  `${XDG_CACHE_HOME:-$HOME/.cache}/whispy/last-capture.au`, overwriting it each
  time with the header `pw-record` gave it. That is the file `-transcribe` can
  read back.
- On Intel GPUs the plugin's default execution mode changes what the small
  decoder and joint networks compute: an 11 second clip that reads correctly on
  the CPU came out as "And" on an Xe iGPU. Whispy asks for
  `EXECUTION_MODE_HINT=ACCURACY` on those two models, which stops the precision
  conversion (and the dynamic quantization that comes with it); the encoder
  keeps the default, which is where the speed is and whose output survives it.
  An 11 second clip comes out in 0.55s that way against 0.51s with the broken
  default and 1.06s with every model on accuracy. The corpus scores the same on
  CPU and GPU, so this is on by default. A precision or execution hint passed
  with `-properties` is left alone and overrides it.
- Built and tested on CPUs, an NPU and an Intel iGPU so far.

## NPU

The [NPU plugin](https://docs.openvino.ai/2026/openvino-workflow/running-inference/inference-devices-and-modes/npu-device.html)
needs models with static shapes. Dynamic shapes on the NPU are a preview
limited to bounded shapes and vision models, and the plugin README still says
they are not supported.

- The encoder, decoder and joint network are static in both the v2 and v3
  exports, so `-device NPU` is fine for them as far as shapes go.
- The mel spectrogram model is dynamic in the v2 export, so it stays on the
  CPU. The VAD is pure Go and never enters OpenVINO.
- If a device cannot compile one of the models, whispy says so on stderr and
  falls back to the CPU for that model instead of refusing to start.

The decoder and the joint network run once per token and once per frame, which
is hundreds of tiny inferences per chunk. Per inference overhead is higher on
the NPU than on the CPU, so the encoder is the part that pays off most. On a
Core Ultra X7 358H, all three models on the NPU ran an 11 second clip in 243ms
against 401ms on the CPU, with the same transcript either way.

On Intel Core Ultra (Panther Lake, e.g. the Core Ultra X7 358H) the NPU is
platform 5010. On Arch this needs the NPU plugin and driver, plus a kernel
with the `intel_vpu` driver:

```
pacman -S openvino-intel-npu-plugin # pulls in intel-npu-driver and compiler
ls /dev/accel/accel0                # present once the driver is loaded
dmesg | grep intel_vpu              # "Initialized intel_vpu" on a good boot
```

### If the NPU rejects a model

Startup prints one line per model that fell back, and a summary of where each
model ended up running, for example:

```
parakeet: joint: NPU, using CPU (compile ...: Compilation failed ...)
parakeet: melspectogram=CPU encoder=NPU decoder=NPU joint=CPU
```

The NPU driver compiler rejects a negative `LogSoftmax` axis (`Got negative
index -1 for Dim` from its `AlignDimensionsForDPU` pass), which the joint
network's final layer carries as `axis="-1"` on a rank 4 tensor. Whispy writes
the equivalent positive axis for the NPU before compiling, in a temporary copy
of the IR, so the shipped model works as it is and nothing beside the model is
changed; every other device compiles the file exactly as it is.
`TestJointSoftmaxAxis` checks that the rewrite does not change the logits: the
two graphs produce identical output in OpenVINO, and decoding only uses the
argmax anyway.

Other NPU properties are worth a try through the same flag, for example
`-properties "NPU_COMPILATION_MODE_PARAMS=optimization-level=0"`.
