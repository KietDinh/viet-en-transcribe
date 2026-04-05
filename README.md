# transcribe-model

A simple script that transcribes an audio file into subtitles using two AI models, one for Vietnamese (PhoWhisper) and one for English (Whisper large-v3). It runs both models and picks the more confident result for each segment, then saves everything as an SRT file.

## Requirements

- Python 3.12 or higher
- A CUDA-compatible GPU (the models run on GPU)

## Setup

1. Clone this repo and go into the folder.
2. Create a virtual environment and activate it:
   ```
   python -m venv .venv
   .venv\Scripts\activate
   ```
3. Install the dependencies:
   ```
   pip install faster-whisper huggingface_hub
   ```

## Usage

1. Put your audio file in the project folder.
2. Open `script.py` and change the `VIDEO` variable to your file name.
3. Run the script:
   ```
   python script.py
   ```
4. The output will be saved as `output.srt`.

## Notes

- The first run will download the PhoWhisper model from HuggingFace, which may take a while.
- The script is designed for audio that mixes Vietnamese and English.
