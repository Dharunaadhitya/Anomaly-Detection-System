import numpy as np
import glob

# Load all .npy feature files from normal videos
normal_feature_files = sorted(glob.glob("features/normal/*.npy"))  # Assuming folder name is features/

# Load and stack them
features_list = [np.load(f) for f in normal_feature_files]
X = np.concatenate(features_list, axis=0)

# Save combined features (optional)
np.save("features/combined/normal_combined_features.npy", X)

print("Shape of all normal features:", X.shape)
