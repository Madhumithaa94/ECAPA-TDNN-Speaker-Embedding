import numpy as np

emb = np.load("embeddings/speaker_embedding.npy")

print("Shape:", emb.shape)
print("Dtype:", emb.dtype)
print("First 10 values:", emb[:10])
print("Mean:", emb.mean())
print("L2 norm:", np.linalg.norm(emb))
