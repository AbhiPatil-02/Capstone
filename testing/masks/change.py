import os

folder_path = "."  # current folder

for filename in os.listdir(folder_path):
    if filename.startswith("img_") and filename.endswith("_crack.png"):
        
        # Step 1: remove "_crack"
        new_name = filename.replace("_crack", "")
        
        # Step 2: replace "img_" with "mask_"
        new_name = new_name.replace("img_", "mask_")
        
        old_path = os.path.join(folder_path, filename)
        new_path = os.path.join(folder_path, new_name)
        
        os.rename(old_path, new_path)

print("Renaming complete!")