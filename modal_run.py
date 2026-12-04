import modal

app = modal.App("cs546-sft")
inp = modal.Volume.from_name("cs546-input")
out = modal.Volume.from_name("cs546-output", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "transformers", "peft", "accelerate", "datasets",
                 "bitsandbytes>=0.46.1", "pandas", "pyarrow", "tqdm",
                 "matplotlib", "papermill", "ipykernel")
    .env({"HF_HOME": "/kaggle/working/hf_cache"})  # reruns skip re-downloading the model
    .add_local_file("team29_reviewer_filtered_sft_clean.ipynb", "/root/nb.ipynb")
)


# Volumes sit at the Kaggle paths so the notebook runs unedited.
@app.function(image=image, gpu="A10G", timeout=24 * 3600,
              volumes={"/kaggle/input": inp, "/kaggle/working": out})
def run():
    import papermill as pm
    try:
        pm.execute_notebook("/root/nb.ipynb", "/kaggle/working/team29_reviewer_filtered_sft_executed.ipynb",
                            kernel_name="python3", log_output=True)
    finally:
        out.commit()  # keep partial results if a cell crashes
