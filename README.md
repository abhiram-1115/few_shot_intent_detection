# Few-shot intent detection

[**Open Intent Lab on Vercel**](https://intent-lab-abhiram.vercel.app/)

Speak or type a short request to see the predicted intent. The hosted app sends requests to Render for processing. Avoid sharing sensitive details.

The React app shows an editable transcript so you can correct a word and run the prediction again. Try “How can I change my PIN?”, “Play some jazz” or “Set a timer for ten minutes”.

## Run locally on Windows

Install Python 3.11 or 3.12 and Node.js 22 LTS. Download your **SimCSE_MAML_best.pt** checkpoint from your saved files. Leave it in Downloads or place it inside the voice folder. The app checks its SHA-256 before loading. The weights are intentionally excluded from Git, so a clone alone cannot make predictions.

From the repository root in PowerShell run

```powershell
cd voice
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
npm ci
npm run build
.\.venv\Scripts\python.exe server.py
```

Use -3.11 if needed. On macOS or Linux use python3 -m venv .venv and replace the Windows Python path with .venv/bin/python. Open http://127.0.0.1:8765 in Chrome or Edge. Allow microphone access, press the mic, speak and press again to finish. Recording stops automatically after 15 seconds. Press Ctrl+C in the terminal to stop the server. Run the last command for subsequent sessions. Rebuild after frontend changes.

The first launch downloads the Princeton SimCSE encoder from Hugging Face and the small US English Vosk model from alphacephei.com. To run offline after setup, set HF_HUB_OFFLINE=1 or point SIM_PATH at the local encoder directory. The server binds to loopback. Audio is sent as 16 kHz mono PCM to this local process and is not written to disk. The app does not send transcripts to a cloud inference service.

## Model and limitations

The training notebook in this repository is the original experiment. The voice app uses a later step-170 checkpoint trained with second-order MAML on a projection and five-way head above frozen SimCSE. It loads the stored projection and head adapted to 21 intents, seven each from Banking77, CLINC and SNIPS. No retraining is needed. The model reads up to 48 tokens. Unsupported queries still receive a label. 

The 21-way Colab text test yielded 397/420 correct. Voice accuracy also depends on transcription. Test checkpoint parity and silence handling from voice with the virtual environment's Python using python -m unittest -v.
