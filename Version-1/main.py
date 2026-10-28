
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider

from entropy import (
    low_entropy_strength,
    high_entropy,
    calculate_entropy
)

# -----------------------------
# 1. Load the original image
# -----------------------------

image = Image.open("images/Mona_Lisa.jpg").convert("RGB")
image.thumbnail((600, 800))

pixels = np.array(image)

# -----------------------------
# 2. Set up the display
# -----------------------------

fig, ax = plt.subplots(figsize=(7, 9))

# Reserve space underneath for the slider
plt.subplots_adjust(bottom=0.18)

# Display the original image
image_display = ax.imshow(pixels)
ax.axis("off")

# Calculate the original entropy
original_entropy = calculate_entropy(pixels)

title = ax.set_title(
    f"Original Image\nEntropy: {original_entropy:.3f} bits/channel"
)

# -----------------------------
# 3. Create the slider
# -----------------------------

slider_axes = fig.add_axes((0.15, 0.08, 0.70, 0.03))

entropy_slider = Slider(
    ax=slider_axes,
    label="Transformation",
    valmin=-100,
    valmax=100,
    valinit=0,
    valstep=1
)

# -----------------------------
# 4. Update the image
# -----------------------------

def update(value):
    """
    Called whenever the slider changes.
    """

    # Read the current slider value
    slider_value = entropy_slider.val

    if slider_value < 0:

        # Convert -100 to -1.0, -50 to -0.5, etc.
        strength = abs(slider_value) / 100

        # Apply low-entropy transformation
        modified_pixels = low_entropy_strength(pixels, strength)

        transformation = "Low Entropy"

    elif slider_value > 0:

        # Convert +50 to 0.5, +100 to 1.0, etc.
        noise_level = slider_value / 100

        # Apply high-entropy transformation
        modified_pixels = high_entropy(
            pixels,
            noise_level,
            seed=42
        )

        transformation = "High Entropy"

    else:

        modified_pixels = pixels
        transformation = "Original Image"

    # Calculate entropy of the modified image
    entropy = calculate_entropy(modified_pixels)

    # Update the displayed image
    image_display.set_data(modified_pixels)

    # Update the title
    title.set_text(
        f"{transformation}\nEntropy: {entropy:.3f} bits/channel"
    )

    # Redraw the figure
    fig.canvas.draw_idle()

# Connect the slider to the update function
entropy_slider.on_changed(update)

# -----------------------------
# 5. Display the program
# -----------------------------

plt.show()
