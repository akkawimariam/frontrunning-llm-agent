# Trained models

* `role_resolver/` - the role resolver (Section 4.4.1): one gradient-boosted classifier per class and role,
  fitted on the training windows (`agent/resolver_fit.py`), thresholds tuned on validation (`agent/resolver_tune.py`).
* `adapter/` - the fine-tuned LoRA adapter (checkpoint 1,200). Not in the repository or the
  Zenodo record: train it with `training/train_qlora.py` and place `adapter_config.json`, `adapter_model.safetensors` and the tokenizer files here,
  or point `FRL_ADAPTER_DIR` to its folder.
