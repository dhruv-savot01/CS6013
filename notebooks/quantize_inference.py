import marimo

__generated_with = "0.9.14"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    return (mo,)


@app.cell
def _(mo):
    mo.md(
        """
        # Int8 Quantization — Inference Sandbox

        Prototyping sandbox for the CS6013 compression submission, meant to run on
        a GPU runtime (e.g. Molab). Loads a model, applies per-channel symmetric
        int8 weight-only quantization (round-to-nearest, no calibration data),
        restores it to bf16, and compares generation output + checkpoint memory
        before/after.

        Once the recipe here looks good, port `quantize_int8_per_channel` /
        `dequantize_int8_per_channel` into a real submission's
        `convert_from_hf_checkpoint` / `convert_to_hf_checkpoint`
        (see `sample_submission/code.py` and `gptq_submission/code.py`).
        """
    )
    return


@app.cell
def _():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    return AutoModelForCausalLM, AutoTokenizer, torch


@app.cell
def _(mo):
    model_name = mo.ui.text(value="Qwen/Qwen3-4B-Instruct-2507", label="Model")
    prompt = mo.ui.text_area(
        value="What is the derivative of x^3 + 2x with respect to x?",
        label="Prompt",
    )
    mo.vstack([model_name, prompt])
    return model_name, prompt


@app.cell
def _(AutoModelForCausalLM, AutoTokenizer, model_name, torch):
    tokenizer = AutoTokenizer.from_pretrained(model_name.value, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_name.value,
        dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    return model, tokenizer


@app.cell
def _(torch):
    def state_dict_bytes(state_dict):
        return sum(
            t.numel() * t.element_size()
            for t in state_dict.values()
            if isinstance(t, torch.Tensor)
        )

    def fmt_mb(n_bytes):
        return f"{n_bytes / (1024**2):.2f} MiB"
    return fmt_mb, state_dict_bytes


@app.cell
def _(torch):
    def generate(model, tokenizer, prompt_text, max_new_tokens=200):
        messages = [{"role": "user", "content": prompt_text}]
        inputs = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt"
        ).to(model.device)
        with torch.no_grad():
            output = model.generate(
                inputs, max_new_tokens=max_new_tokens, do_sample=False
            )
        return tokenizer.decode(output[0, inputs.shape[1] :], skip_special_tokens=True)
    return (generate,)


@app.cell
def _(torch):
    def quantize_int8_per_channel(state_dict):
        """Per-output-channel symmetric int8 RTN quantization of 2D weights."""
        quantized = {}
        for name, tensor in state_dict.items():
            if tensor.ndim == 2 and min(tensor.shape) > 1:
                w = tensor.detach().to(torch.float32)
                scale = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127.0
                q = (w / scale).round().clamp(-127, 127).to(torch.int8)
                quantized[name] = {
                    "q": q.cpu(),
                    "scale": scale.squeeze(1).to(torch.float16).cpu(),
                }
            else:
                quantized[name] = {"tensor": tensor.detach().cpu()}
        return quantized

    def dequantize_int8_per_channel(quantized, dtype=torch.bfloat16):
        restored = {}
        for name, entry in quantized.items():
            if "q" in entry:
                w = entry["q"].to(torch.float32) * entry["scale"].to(torch.float32).unsqueeze(1)
                restored[name] = w.to(dtype)
            else:
                restored[name] = entry["tensor"].to(dtype)
        return restored
    return dequantize_int8_per_channel, quantize_int8_per_channel


@app.cell
def _(generate, model, prompt, tokenizer):
    baseline_output = generate(model, tokenizer, prompt.value)
    baseline_output
    return (baseline_output,)


@app.cell
def _(
    dequantize_int8_per_channel,
    fmt_mb,
    model,
    quantize_int8_per_channel,
    state_dict_bytes,
    torch,
):
    original_sd = {k: v.clone() for k, v in model.state_dict().items()}
    original_bytes = state_dict_bytes(original_sd)

    quantized_sd = quantize_int8_per_channel(original_sd)
    quantized_bytes = sum(
        (
            entry["q"].numel() * entry["q"].element_size()
            + entry["scale"].numel() * entry["scale"].element_size()
        )
        if "q" in entry
        else entry["tensor"].numel() * entry["tensor"].element_size()
        for entry in quantized_sd.values()
    )

    restored_sd = dequantize_int8_per_channel(quantized_sd, dtype=torch.bfloat16)
    model.load_state_dict(restored_sd, strict=True)

    print(f"original:  {fmt_mb(original_bytes)}")
    print(
        f"quantized: {fmt_mb(quantized_bytes)} "
        f"({quantized_bytes / original_bytes:.1%} of original)"
    )
    return (quantized_sd,)


@app.cell
def _(generate, model, prompt, tokenizer):
    quantized_output = generate(model, tokenizer, prompt.value)
    quantized_output
    return (quantized_output,)


@app.cell
def _(baseline_output, mo, quantized_output):
    mo.hstack(
        [
            mo.vstack([mo.md("**Baseline (bf16)**"), mo.md(baseline_output)]),
            mo.vstack([mo.md("**Quantized (int8 → bf16)**"), mo.md(quantized_output)]),
        ]
    )
    return


@app.cell
def _(mo):
    mo.md(
        """
        ## Push compressed checkpoint to Hugging Face

        Token needs **write** access. Generate one at
        huggingface.co/settings/tokens — paste it into the password field below,
        it is never written back into this file (only the empty-default widget
        definition is). Don't rely on Molab's Secrets feature for this token:
        forked/shared notebooks can carry secrets along with them, so a live
        password field you re-enter each session is safer for a write-scoped
        credential.
        """
    )
    return


@app.cell
def _(mo):
    hf_token = mo.ui.text(label="HF token (write access)", kind="password")
    repo_id = mo.ui.text(
        value="your-username/qwen3-4b-int8-cs6013",
        label="HF repo id",
    )
    mo.vstack([hf_token, repo_id])
    return hf_token, repo_id


@app.cell
def _(model_name, quantized_sd, torch):
    compressed_path = "compressed.pt"
    torch.save(
        {
            "model_name": model_name.value,
            "quant_scheme": "int8_per_channel_symmetric_rtn",
            "state_dict": quantized_sd,
        },
        compressed_path,
    )
    compressed_path
    return (compressed_path,)


@app.cell
def _(mo):
    push_button = mo.ui.run_button(label="Push to Hugging Face Hub")
    push_button
    return (push_button,)


@app.cell
def _(compressed_path, hf_token, push_button, repo_id):
    if push_button.value:
        from huggingface_hub import HfApi, create_repo

        create_repo(repo_id.value, token=hf_token.value, exist_ok=True)
        HfApi().upload_file(
            path_or_fileobj=compressed_path,
            path_in_repo="compressed.pt",
            repo_id=repo_id.value,
            token=hf_token.value,
        )
        print(f"Pushed to https://huggingface.co/{repo_id.value}")
    return


if __name__ == "__main__":
    app.run()
