"""
encoders.py — extract frozen image embeddings ONCE, save to .npy, never train the encoder.

This is the only step that wants a GPU; run it on a free Colab/Kaggle T4 if your laptop is slow.
Default: DINOv2-small (light). Swap for BiomedCLIP for a medical-pretrained encoder.

Pseudo-usage (fill in your dataset's image iterator):

    from transformers import AutoModel, AutoImageProcessor
    import torch, numpy as np

    proc  = AutoImageProcessor.from_pretrained("facebook/dinov2-small")
    model = AutoModel.from_pretrained("facebook/dinov2-small").eval()
    embs = []
    with torch.no_grad():
        for batch in image_loader:                 # batch of PIL images / tensors
            inputs = proc(images=batch, return_tensors="pt")
            out = model(**inputs).last_hidden_state[:, 0]   # CLS token -> (B, 384)
            embs.append(out.cpu().numpy())
    np.save("img_emb.npy", np.concatenate(embs))

Keep the patient ordering identical to your tabular table so rows align.
"""
