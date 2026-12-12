# Crescendo - Edge Wake Word Detection

[View the SIH presentation](CRESCENDO-SIH-Presentation.pdf) · [Training, weights, and reproduction](training/)

Crescendo listens for its wake word on an ESP32-S3. Once the device verifies “Crescendo,” it opens a command session with a speech recognition endpoint, plays a readiness tone, and streams the next utterance. Audio used for idle listening stays on the device.

We built the prototype for Smart India Hackathon problem SIH26172. The submitted RT3 design uses a compact INT8 model and combines global, temporal, and phonetic evidence for the wake decision.

## Build and run

Connect an INMP441 to 3.3 V and GND. Connect BCLK, WS, and DOUT to GPIO 4, 5, and 6. Tie L/R to 3.3 V for the right channel. Connect the signal pin of a 3.3 V passive piezo module to GPIO 7.

From the repository root, run the speech recognition endpoint in PowerShell:

~~~powershell
.\SETUP_WIFI_ASR.ps1
.\RUN_WIFI_ASR.ps1
~~~

Put the ESP32 and the endpoint on the same network. In an ESP-IDF 5.4.4 shell, switch to the `esp32` directory and run `idf.py menuconfig`. Under **CRESCENDO hardware**, enter the Wi-Fi credentials and endpoint address. The default TCP port is 8765.

~~~powershell
idf.py build
idf.py -p COM3 flash monitor
~~~

Replace COM3 with the board's serial port. Say “Crescendo,” wait for the readiness tone, then speak a command.

## Where the model lives

The firmware builds with the deployed weights already included. [The INT8 acoustic encoder](core/src/int8_candidate_data.cpp) and [joint fusion parameters](core/src/joint_fusion_data.cpp) are compiled into the firmware. The [training directory](training/) contains the PyTorch training code and the recovered CTC5 checkpoints, plus the technical path from audio collection to the firmware model.

[ESP32 firmware](esp32/) · [Model and inference](core/) · [Speech recognition endpoint](tools/crescendo_wifi_asr_server.py)

## Hardware measurements

The September 26 RT3 run recorded 243.4 KB peak RAM and 6.62% maximum idle CPU. It logged two completed command streams and zero dropped transport blocks. The run summary marked the aggregate functional check incomplete or failed.
