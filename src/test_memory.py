import torch
from model import TreeDBHModel
from data.dummy import make_dummy_batch
import gc

def test_memory():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running on device: {device}")
    if torch.cuda.is_available():
        print(f"GPU Name: {torch.cuda.get_device_name(0)}")
        
    model = TreeDBHModel().to(device)
    model.train() # Make sure gradients are tracked for realistic memory usage

    batch_size = 1
    max_batch = 0

    try:
        while True:
            # Generate dummy batch
            batch = make_dummy_batch(batch_size=batch_size) 
            
            # Move to GPU
            images = batch['views'].to(device)
            mask = batch['view_mask'].to(device)
            
            # Forward pass
            out = model(images, mask)
            
            # Dummy backward pass to test full training memory footprint
            loss = out.sum()
            loss.backward()
            
            # Clear references and cache before the next iteration
            del batch, images, mask, out, loss
            model.zero_grad()
            gc.collect()
            torch.cuda.empty_cache()
            
            print(f"Batch size {batch_size} fits.")
            max_batch = batch_size
            batch_size += 1
            
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            print(f"\n[OOM Reached] Max batch size for this GPU is: {max_batch}")
            # Free up memory explicitly on crash
            torch.cuda.empty_cache()
        else:
            raise e

if __name__ == "__main__":
    test_memory()
