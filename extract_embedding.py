import os
import torch
import torchaudio
import numpy as np

from speechbrain.inference import EncoderClassifier
from speechbrain.utils.fetching import LocalStrategy

AUDIO_PATH = "audio/speaker.wav"

waveform, sr = torchaudio.load(AUDIO_PATH)

if waveform.shape[0] > 1:
    waveform = waveform.mean(dim=0, keepdim=True)

if sr != 16000:
    resampler = torchaudio.transforms.Resample(sr, 16000)
    waveform = resampler(waveform)
    sr = 16000

duration = waveform.shape[1] / sr
print(f"Audio duration: {duration:.2f} seconds")

if duration < 3.0:
    raise ValueError("Audio too short for ECAPA")

ecapa = EncoderClassifier.from_hparams(
    source="speechbrain/spkrec-ecapa-voxceleb",
    savedir="pretrained_ecapa",
    run_opts={"device": "cpu"},
    local_strategy=LocalStrategy.COPY
)

with torch.no_grad():
    embedding = ecapa.encode_batch(waveform)

embedding = embedding.squeeze().cpu().numpy()

print("Embedding shape:", embedding.shape)

os.makedirs("embeddings", exist_ok=True)
np.save("embeddings/speaker_embedding.npy", embedding)

print("Speaker embedding saved to embeddings/speaker_embedding.npy")
