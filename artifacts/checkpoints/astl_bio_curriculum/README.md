# ASTL bio-curriculum best checkpoint

The full best checkpoint is hosted on Hugging Face Hub:

- https://huggingface.co/khoiphan36/ASTL-weights

Download it after cloning:

```bash
hf download khoiphan36/ASTL-weights \
  best.npz best_optimizer.npz best_meta.json \
  --repo-type model \
  --local-dir artifacts/checkpoints/astl_bio_curriculum
```

`best_meta.json` is also kept in Git for quick inspection. The source best
checkpoint is step 1800 with validation loss 11.4804.
