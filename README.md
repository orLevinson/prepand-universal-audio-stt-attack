# Universal prepended audio attack on Whisper

Trains a single 0.5-second audio clip that, when prepended to speech, pushes OpenAI's Whisper `base` model to end its transcription immediately.

## What it does

Whisper decodes text token by token and stops at an `<|endoftext|>` token. This project optimises one short "universal" audio prefix so that, for any utterance it is placed in front of, the first predicted token is `<|endoftext|>`. The aim is to mute or obfuscate the transcription of the speech that follows.

## How it works

- The prefix is a raw waveform tensor (0.5 s at 16 kHz), initialised with random noise and marked as the only trainable parameter.
- Training data: English clips from the `google/fleurs` (`en_us`) dataset, each cut or padded to 2 seconds.
- Each step concatenates prefix + clip, pads to Whisper's 30-second window, computes the log-mel spectrogram and runs Whisper's encoder and decoder.
- Loss: cross-entropy between the decoder's next-token logits and the `<|endoftext|>` token. Optimiser: Adam, learning rate 1e-2, 30 epochs.

Two variants:

- `english-multilangual/`: decoder prompt is the start-of-transcript token only; 500 training clips.
- `english-targeted/`: decoder prompt is start-of-transcript plus the English language token; 100 training clips.

Each folder also contains an already-trained prefix.

## Tech stack

Python, PyTorch, torchaudio, openai-whisper, Hugging Face `datasets`, ffmpeg.

## Running

```bash
pip install torch torchaudio datasets git+https://github.com/openai/whisper.git
sudo apt-get install ffmpeg   # Ubuntu-based systems

cd english-multilangual && python main6-multilanguage.py
# or
cd english-targeted && python main6-targeted.py
```

To use a prefix, prepend the generated WAV to an existing audio file and transcribe the result with Whisper.

## Status and limitations

- Research prototype; trained and targeted at Whisper `base` only.
- No evaluation script is included.
- The prefix amplitude is not constrained, so the clip is not designed to be inaudible.
