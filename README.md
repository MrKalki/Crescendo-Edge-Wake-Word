# Crescendo

[View the SIH presentation](CRESCENDO-SIH-Presentation.pdf) · [Download the RT3 source and setup guide](Crescendo-RT3-Source.zip)

Crescendo is an ESP32-S3 voice activator built by Team IDK for Smart India Hackathon problem SIH26172. The device verifies the word **Crescendo** locally, then opens a command session with a remote speech recognizer.

## How it works

An INMP441 microphone supplies 16 kHz mono audio. A quantized acoustic model and three verification branches check the overall sound, the progression of the word, and common phonetic confusions. Once a wake is accepted, the device requests an acknowledgement on an existing TCP connection, plays a readiness tone, and streams the subsequent command audio to the recognition endpoint.

## Hardware measurements

The September 26 RT3 hardware run recorded 243.4 KB peak RAM and 6.62% maximum idle CPU usage. The log recorded two completed command streams and zero dropped transport blocks. The run summary flagged the aggregate functional check as incomplete or failed.
