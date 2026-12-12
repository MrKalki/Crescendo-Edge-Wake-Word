# Crescendo — Edge Wake-Word Detection

[View the SIH presentation](CRESCENDO-SIH-Presentation.pdf)

Crescendo listens for its wake word on an ESP32-S3. Once the device verifies “Crescendo,” it opens a command session with a speech recognition endpoint, plays a readiness tone, and streams the next utterance. The microphone audio used for idle listening stays on the device.

We built this prototype for Smart India Hackathon problem SIH26172. The September 26 RT3 firmware uses a compact INT8 acoustic encoder and combines global, temporal, and phonetic evidence for the wake decision.

## Project layout

- [ESP32-S3 firmware](esp32/) — microphone capture, wake verification, Wi-Fi transport, and board configuration.
- [Wake-word model](core/) — frontend, inference code, and quantized model parameters.
- [Speech recognition endpoint](tools/crescendo_wifi_asr_server.py) — receives framed PCM audio and transcribes the command with Faster-Whisper.

## Run the prototype

Connect the INMP441 microphone to 3.3 V and GND, BCLK to GPIO 4, WS to GPIO 5, and DOUT to GPIO 6. Tie L/R to 3.3 V to select the right channel. Connect the signal pin of a 3.3 V passive buzzer module to GPIO 7.

Start the endpoint from the repository root in PowerShell. The ESP32 and the endpoint should be on the same network.

~~~powershell
.\SETUP_WIFI_ASR.ps1
.\RUN_WIFI_ASR.ps1
~~~

In an ESP-IDF 5.4.4 shell, change into the esp32 directory. Run idf.py menuconfig and enter the Wi-Fi network name, password, and endpoint address under **CRESCENDO hardware**. The default endpoint port is 8765.

~~~powershell
idf.py build
idf.py -p COM3 flash monitor
~~~

Replace COM3 with the board’s serial port. Say “Crescendo,” wait for the readiness tone, then speak a short command.

## Hardware measurements

The September 26 run recorded 243.4 KB peak RAM and 6.62% maximum idle CPU. It logged two completed command streams and zero dropped transport blocks. The aggregate functional check was flagged incomplete or failed. The published configuration uses the same measured build profile with local network settings cleared.
