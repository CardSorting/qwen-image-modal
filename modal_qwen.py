import modal
import torch
import os

app = modal.App("qwen-image-2512")

# Create a volume to persist model weights
model_volume = modal.Volume.from_name("qwen-models", create_if_missing=True)
VOLUME_PATH = "/models"
MODEL_NAME = "Qwen/Qwen-Image-2512"

# Define the image with necessary dependencies
# Note: Diffusers needs to be installed from source as per model card
image = (
    modal.Image.debian_slim()
    .apt_install("git")
    .pip_install(
        "torch",
        "transformers",
        "accelerate",
        "sentencepiece",
        "protobuf",
        "hf_transfer",
        "fastapi"
    )
    .pip_install("git+https://github.com/huggingface/diffusers")
)

@app.cls(
    gpu="A100-80GB",
    image=image,
    volumes={VOLUME_PATH: model_volume},
    timeout=3600,  # Allow 1 hour for large model download/inference
    enable_memory_snapshot=True
)
class QwenImage:
    @modal.enter()
    def enter(self):
        from diffusers import DiffusionPipeline
        import torch

        print(f"Checking for model in {VOLUME_PATH}...")
        
        # We can try to load from the volume path if we downloaded it there,
        # or just rely on huggingface cache which can also be moved to a volume.
        # For simplicity and performance with hf_transfer, let's configure HF cache to be on the volume.
        os.environ["HF_HOME"] = VOLUME_PATH
        
        # Enable faster downloads
        os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
        try:
             import hf_transfer
        except ImportError:
             # Just in case we want to ensure it's there
             pass

        print("Loading pipeline to CPU for snapshotting...")
        # Load to CPU. This works well with memory snapshotting.
        # We will move to GPU in generate().
        self.pipe = DiffusionPipeline.from_pretrained(
            MODEL_NAME, 
            torch_dtype=torch.bfloat16,
            cache_dir=VOLUME_PATH
        )
        print("Model loaded to CPU successfully. Ready for snapshot.")

    @modal.method()
    def generate(self, prompt, negative_prompt="", aspect_ratio="16:9"):
        import torch
        
        aspect_ratios = {
            "1:1": (1280, 1280),
            "16:9": (1584, 896),
            "9:16": (896, 1584),
            "4:3": (1440, 1080),
            "3:4": (1080, 1440),
            "3:2": (1584, 1056),
            "2:3": (1056, 1584),
        }
        
        width, height = aspect_ratios.get(aspect_ratio, aspect_ratios["16:9"])
        print(f"Generating image with prompt: {prompt[:50]}... Size: {width}x{height}")

        # Move to GPU if not already there (handling snapshot restore case)
        if self.pipe.device.type != "cuda":
            print("Moving model to GPU...")
            self.pipe.to("cuda")

        image = self.pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            width=width,
            height=height,
            num_inference_steps=50,
            true_cfg_scale=4.0, # As per example code
            generator=torch.Generator(device="cuda").manual_seed(42) # Fixed seed for reproducibility in test
        ).images[0]

        # Convert to bytes for return
        import io
        byte_stream = io.BytesIO()
        image.save(byte_stream, format="PNG")
        return byte_stream.getvalue()

    @modal.fastapi_endpoint(method="POST", docs=True)
    def api_generate(self, item: dict):
        from fastapi import Response
        
        # Simple extraction from dict to avoid Pydantic import issues if not in image yet
        # though we should probably add pydantic to imports if we want validation.
        # But `item: dict` is safe and universally available.
        prompt = item.get("prompt", "")
        negative_prompt = item.get("negative_prompt", "")
        aspect_ratio = item.get("aspect_ratio", "16:9")
        
        if not prompt:
            return Response(content="Prompt is required", status_code=400)
            
        print(f"API Request: {prompt[:30]}...")
        image_bytes = self.generate.local(prompt, negative_prompt, aspect_ratio)
        
        return Response(content=image_bytes, media_type="image/png")


@app.local_entrypoint()
def main():
    qwen = QwenImage()
    
    prompt = '''A 20-year-old East Asian girl with delicate, charming features, wandering through a bioluminescent forest at twilight. The trees glow with soft blue and purple hues, and fireflies dance around her. She wears a flowing white dress that reflects the ethereal light. The atmosphere is magical and serene.'''
    negative_prompt = "low quality, low resolution, deformed, distorted, blur, bad anatomy, bad hands, text, watermark"
    
    print("Sending generation request...")
    image_bytes = qwen.generate.remote(prompt, negative_prompt)
    
    output_filename = "qwen_output.png"
    with open(output_filename, "wb") as f:
        f.write(image_bytes)
    
    print(f"Image saved to {output_filename}")
