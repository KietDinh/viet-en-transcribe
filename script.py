import os
import huggingface_hub
from faster_whisper import WhisperModel

# the audio file to transcribe
VIDEO = "Bản ghi âm mới 45.mp3"

# download PhoWhisper from HuggingFace and load it
# PhoWhisper is a Vietnamese speech model
print("Loading PhoWhisper (Vietnamese model)...")
model_path = huggingface_hub.snapshot_download(
    repo_id="quocphu/PhoWhisper-ct2-FasterWhisper",
    allow_patterns="PhoWhisper-large-ct2-fasterWhisper/*"
)
vi_model_path = os.path.join(model_path, "PhoWhisper-large-ct2-fasterWhisper")
vi_model = WhisperModel(vi_model_path, device="cuda", compute_type="float16")

# load Whisper large-v3, this one handles English well
print("Loading Whisper large-v3 (English model)...")
en_model = WhisperModel("large-v3", device="cuda", compute_type="float16")

# run both models on the same audio file
print("Transcribing with Vietnamese model...")
vi_segments, _ = vi_model.transcribe(VIDEO, beam_size=5)

print("Transcribing with English model...")
en_segments, _ = en_model.transcribe(VIDEO, beam_size=5)

# convert the segments into a plain list so we can loop over them
def to_list(segments):
    return [{"start": s.start, "end": s.end,
             "text": s.text, "avg_logprob": s.avg_logprob}
            for s in segments]

vi_list = to_list(vi_segments)
en_list = to_list(en_segments)

# for each segment, pick whichever model was more confident
# avg_logprob is the confidence score, higher is better
merged = []
for v, e in zip(vi_list, en_list):
    best = v if v["avg_logprob"] >= e["avg_logprob"] else e
    merged.append(best)

# convert seconds to SRT timestamp format (hh:mm:ss,ms)
def fmt_time(t):
    h, m, s = int(t // 3600), int((t % 3600) // 60), t % 60
    return f"{h:02}:{m:02}:{s:06.3f}".replace(".", ",")

# write everything to an SRT subtitle file
with open("output.srt", "w", encoding="utf-8") as f:
    for i, seg in enumerate(merged, 1):
        f.write(f"{i}\n{fmt_time(seg['start'])} --> {fmt_time(seg['end'])}\n{seg['text'].strip()}\n\n")

print("Done! Saved to output.srt")