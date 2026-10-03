import torch
from model import TreeDBHModel
from data.dummy import make_dummy_batch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = TreeDBHModel().to(device)
batch_size = 1

try:
    while True:
        # Get the batch from Soukaina's function
        batch = make_dummy_batch(batch_size=batch_size) 
        
        # Check her exact dictionary keys in src/data/dummy.py if this throws an error
        images = batch['images'].to(device)
        mask = batch['view_mask'].to(device)
        
        out = model(images, mask)
        print(f"Batch size {batch_size} fits.")
        batch_size += 1
        torch.cuda.empty_cache()
        
except RuntimeError as e:
    if "out of memory" in str(e).lower():
        print(f"Max batch size for V100 is: {batch_size - 1}")
    else:
        raise e
