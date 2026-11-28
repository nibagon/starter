# SmolVLM2 object finder

Fine-tunes the SmolVLM2-500M inside `nibagon/rc-smolvla-base` (`smolvlm2/`) to output, for one camera
frame, a line per visible object: `label box x0 y0 x1 y1 [point|head|tip x y]`, coordinates in 0..999.
Labels: `fixture`, `tray`, `bore_m16/24/30`, `hex_m24/30/36`, every kit bolt, nut and washer.
Ground truth comes from the simulator (exact poses projected through each camera, occlusion from depth).

| File | Role |
|---|---|
| `gen_data.py` | Renders current + goal frames of public, guessed-hidden (`packs/`) and random tasks, writes JPEGs + JSONL |
| `modal_gen.py` | Runs `gen_data.py` in shards on Modal into the `rc-vlm-data` volume |
| `modal_train.py` | `train` (H100, judged-image torch/transformers) and `evaluate` (box P/R at IoU 0.5, point error, latency) |
| `detector.py` | Inference wrapper for a policy: JPEG bytes in, parsed objects out |
| `vlm_common.py` | Prompt, chat format, output parser |

```sh
modal run --detach training/vlm/modal_gen.py --run v1 --episodes 6000 --shards 50
modal run --detach training/vlm/modal_train.py::train --run v1 --name ft1 --epochs 2
modal run training/vlm/modal_train.py::evaluate --run v1 --name ft1 --limit 300
```
