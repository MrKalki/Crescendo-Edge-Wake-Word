# Crescendo evaluation

The results below come from the SIH26172 submission and its September 26 RT3 integration log. Each row describes a separate test. The detection results apply to the recorded conditions and sample sizes.

| Test | Result | What it measures |
| --- | --- | --- |
| Physical ESP32-S3 idle monitoring | 243.4 KB peak total RAM, including PSRAM. CPU averaged 6.50% and reached 6.62% | Resource use during the reported measurement window |
| Deployed model footprint | 126.5 KB | Model components and supporting model data in decimal KB |
| Local wake verification | 877–908 ms | On-device verification time |
| ASR activation | 11–15 ms | Acceptance to ASR acknowledgement over an existing TCP connection |
| Multi-speaker live wake trials | 58 of 60 detected (96.67%) | Observed live detection recall |
| Recorded clips, offline CPU replay | 236 of 249 target clips detected. 127 of 128 non-target clips rejected | Quantized model replay on a computer using 377 clips captured through the prototype microphone |
| Model-direct background audio | One false wake over 24 processed audio-hours | False detections on prerecorded background material |
| Live microphone exposure | No false wakes observed over roughly 7–8 hours | Observed false activations in the college environment |

## Command handoff

The device keeps the TCP connection open. After wake acceptance it requests an ASR session, waits for acknowledgement, and plays the readiness tone. It sends post-tone PCM in binary frames with sequence numbers, byte counts, and CRC32 checks. Faster-Whisper runs at the remote endpoint.

The September 26 integration log registered two command completion events with 800 samples each (50 ms at 16 kHz) and zero dropped transport blocks. The capture began after boot and missed the startup marker required by the aggregate check. The run therefore confirms limited packet handoff. Transcript accuracy and a complete end-to-end command run remain unverified by that log.

See the [SIH presentation](CRESCENDO-SIH-Presentation.pdf), [training pipeline](training/), and [firmware configuration](esp32/).
