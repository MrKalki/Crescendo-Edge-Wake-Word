# Training and reproduction

## What can be reproduced

The [ESP32 setup](../README.md#build-and-run) builds the firmware with the released INT8 weights. For host-side training, this directory includes the base CrescendoCTC5 trainer, the A3 fine-tuning code, and two tensor-identical checkpoints with local run metadata removed. The original recordings and field-session labels are not included. A new dataset can exercise the documented training code, while an exact retrain also requires the original corpus, held-out sessions, and the complete final distillation and export pipeline.

## How we trained Crescendo

1. **Build and audit the corpus.** We collected 1,086 recordings (302 target and 784 non-target), including similar-sounding phrases. We set aside 48 suspect clips and retained 1,038. Development validation used a speaker holdout. If you collect new clips, set validation speaker IDs in [data.py](src/data.py) so the same person stays on one side of the split.
2. **Train the acoustic encoder.** Convert recordings to 16 kHz mono and use 24 magnitude-mel bands with PCEN, a 25 ms window, and a 10 ms hop. CrescendoCTC5 is a causal 64-channel convolutional encoder. It predicts blank and five ordered wake-word states using CTC. The trainer uses AdamW, augmentation, and a hard-negative stage.
3. **Improve state completion.** A3 starts from frozen CTC5 weights and adds a weakest-state objective, pressure against incomplete negative paths, and per-state margins. The run used a labeled field session for hard negatives and evaluated on a separate session.
4. **Distill the verifier.** During development, `facebook/wav2vec2-lv-60-espeak-cv-ft` provided phonetic evidence. The deployed firmware uses a compact student and combines calibrated scores as `0.50G + 0.35T + 0.15P`. G measures overall acoustic shape, T checks the five-state progression, and P uses the PCLR8 phonetic branch to score confusions.
5. **Export and deploy.** Quantized encoder and fusion parameters are included in [int8_candidate_data.cpp](../core/src/int8_candidate_data.cpp) and [joint_fusion_data.cpp](../core/src/joint_fusion_data.cpp). The submission reported a 126.5 KB deployed model footprint. The remote Faster-Whisper endpoint transcribes commands after the wake decision.

## Run base training

Both training scripts require a CUDA-enabled PyTorch environment. Check that `torch.cuda.is_available()` is true before running them. From the `training` directory:

~~~powershell
python -m pip install -r requirements.txt
python -m src.train --pos-root data/positive --neg-root data/negative --project-root . --seeds 1 2 3
~~~

The two input roots contain WAV files. The current loader recognizes speaker IDs in names such as `sam1_take01.wav` and uses the validation speaker set in [data.py](src/data.py). For a new collection, update that set to match your speaker IDs. The base trainer requires at least 10 positive and 20 negative validation clips. An optional `quarantine_filenames.txt` in the project root excludes specified filenames. The trainer writes its selected base checkpoint to `results/CRESCENDO_CTC5_PCEN_FROZEN.pt`.

## Fine-tune with A3

The fine-tuner accepts training and held-out session directories containing `field_labels.csv`, `candidates.csv`, and the candidate WAVs referenced in the CSVs. The labels file has `event_id,proposal_id,label`, where `label` is `TRUE` or `FALSE`. The candidates file uses `proposal_id,tight_wav,normal_wav,loose_wav`. Supply all three cuts in the session root or `candidate_cuts/`. If filenames are omitted, the loader looks for names such as `candidate_0001_tight.wav`, with corresponding normal and loose cuts. To start from the published base checkpoint, copy it into the results directory:

~~~powershell
New-Item -ItemType Directory -Force results
Copy-Item checkpoints/CRESCENDO_CTC5_PCEN_FROZEN.pt results/
python -m src.train_v5_statecomplete --pos-root data/positive --neg-root data/negative --project-root . --train-session sessions/train --test-session sessions/heldout --run-name a3 --variants A3 --epochs 10 --seed 3 --lr 0.0003
~~~

- [Frozen base checkpoint](checkpoints/CRESCENDO_CTC5_PCEN_FROZEN.pt)
- [A3 checkpoint](checkpoints/A3.pt)

The A3 checkpoint is a host training artifact. The firmware uses the embedded INT8 parameter arrays.
