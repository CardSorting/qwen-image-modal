import modal
import time

def test_generation():
    print("Connecting to deployed app...")
    QwenImage = modal.Cls.from_name("qwen-image-2512", "QwenImage")
    
    qwen = QwenImage()
    
    prompt = "A futuristic city floating in the clouds, golden hour lighting, cinematic composition."
    
    print("Sending generation request (this should trigger snapshot restore if applicable)...")
    start_time = time.time()
    
    # Run remote generation
    image_bytes = qwen.generate.remote(prompt)
    
    end_time = time.time()
    print(f"Generation completed in {end_time - start_time:.2f} seconds.")
    
    with open("qwen_optimized_output.png", "wb") as f:
        f.write(image_bytes)
    print("Image saved to qwen_optimized_output.png")

if __name__ == "__main__":
    test_generation()
