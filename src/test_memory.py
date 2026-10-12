import gc
import torch
from model import TreeDBHModel, compute_loss
from data.dummy import make_dummy_batch


def test_memory():
    """
    Stress-tests GPU VRAM to determine the maximum batch size that fits in memory
    during a realistic forward and backward training pass.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running on device: {device}")
    if torch.cuda.is_available():
        print(f"GPU Name: {torch.cuda.get_device_name(0)}")
        
    model = TreeDBHModel().to(device)
    model.train()  # Ensures gradients and activations are retained for backprop

    batch_size = 1
    max_batch = 0

    try:
        while True:
            # Generate synthetic batch according to data contract
            batch = make_dummy_batch(batch_size=batch_size) 
            
            # Transfer views and mask to target compute device
            images = batch["views"].to(device)
            mask = batch["view_mask"].to(device)
            
            # Forward pass
            out = model(images, mask)
            
            # Compute multi-task loss (circle MSE + DBH MSE + overlap loss)
            loss = compute_loss(out, batch)
            loss.backward()
            
            # Explicit cleanup between iterations to avoid gradual memory accumulation
            del batch, images, mask, out, loss
            model.zero_grad()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            print(f"Batch size {batch_size} fits.")
            max_batch = batch_size
            batch_size += 1
            
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            print(f"\n[OOM Reached] Max batch size for this GPU is: {max_batch}")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        else:
            raise e


if __name__ == "__main__":
    test_memory()
