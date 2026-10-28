
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt


'''
from entropy import high_entropy, calculate_entropy

# Load the original image
image = Image.open("images/Mona_Lisa.jpg").convert("RGB")

# Resize for faster processing
image.thumbnail((600, 800))

# Convert to NumPy array
pixels = np.array(image)

# Generate images with different noise levels
high_25 = high_entropy(pixels, 0.25)
high_50 = high_entropy(pixels, 0.50)
high_75 = high_entropy(pixels, 0.75)
high_100 = high_entropy(pixels, 1.00)

# Store images and their labels
images = [pixels, high_25, high_50, high_75, high_100]

titles = [
    "Original",
    "25% Noise",
    "50% Noise",
    "75% Noise",
    "100% Noise"
]

# Calculate entropy for each image
entropies = []

for img in images:
    entropies.append(calculate_entropy(img))

# Print results
print("High-Entropy Image Results")
print("--------------------------")

for title, entropy in zip(titles, entropies):
    print(f"{title}: {entropy:.3f} bits/channel")

# Display all images side by side
fig, axes = plt.subplots(1, 5, figsize=(16, 7))

for ax, img, title, entropy in zip(axes, images, titles, entropies):
    ax.imshow(img)
    ax.set_title(f"{title}\nEntropy: {entropy:.3f} bits")
    ax.axis("off")

plt.tight_layout()
plt.show()

'''
# Import our custom entropy function
from entropy import low_entropy

# Load the original image
image = Image.open("images/Mona_Lisa.jpg").convert("RGB")

# Resize for faster processing
image.thumbnail((600, 800))

# Convert to NumPy array
pixels = np.array(image)

# Generate versions with fewer available colors
low_16 = low_entropy(pixels, 16)
low_4 = low_entropy(pixels, 4)
low_2 = low_entropy(pixels, 2)

# Create a figure containing four images
fig, axes = plt.subplots(1, 4, figsize=(14, 7))

# Store images and titles for easier plotting
images = [pixels, low_16, low_4, low_2]
titles = [
    "Original",
    "16 Levels",
    "4 Levels",
    "2 Levels"
]

# Display all four images
for ax, img, title in zip(axes, images, titles):
    ax.imshow(img)
    ax.set_title(title)
    ax.axis("off")

plt.tight_layout()
plt.show()