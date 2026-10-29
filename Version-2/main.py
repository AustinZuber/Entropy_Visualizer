

from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider

from entropy import (
    low_entropy,
    high_entropy,
    calculate_entropy,
    calculate_local_difference
)


# ----------------------------------
# 1. Load the original image
# ----------------------------------

image = Image.open("images/Mona_Lisa.jpg").convert("RGB")
image.thumbnail((600, 800))

pixels = np.array(image)

# Calculate measurements for the original image
original_entropy = calculate_entropy(pixels)
original_difference = calculate_local_difference(pixels)


# ----------------------------------
# 2. Set up the display
# ----------------------------------

fig, ax = plt.subplots(figsize=(8, 10))

# Leave enough room for three sliders
plt.subplots_adjust(bottom=0.25, top=0.90)

# Display the original image
image_display = ax.imshow(pixels)
ax.axis("off")

# Initial title
title = ax.set_title(
    f"Original Image\n"
    f"Shannon Entropy: {original_entropy:.3f} bits/channel\n"
    f"Local Difference: {original_difference:.2f}",
    fontsize=12
)


# ----------------------------------
# 3. Create the sliders
# ----------------------------------

# Main entropy slider
entropy_axes = fig.add_axes((0.20, 0.17, 0.65, 0.025))

entropy_slider = Slider(
    ax=entropy_axes,
    label="Transformation",
    valmin=-100,
    valmax=100,
    valinit=0,
    valstep=1
)

# Neighbor repulsion slider
repulsion_axes = fig.add_axes((0.20, 0.11, 0.65, 0.025))

repulsion_slider = Slider(
    ax=repulsion_axes,
    label="Repulsion",
    valmin=0,
    valmax=100,
    valinit=50,
    valstep=1
)

# Randomness slider
randomness_axes = fig.add_axes((0.20, 0.05, 0.65, 0.025))

randomness_slider = Slider(
    ax=randomness_axes,
    label="Randomness",
    valmin=0,
    valmax=100,
    valinit=50,
    valstep=1
)


# ----------------------------------
# 4. Update the image
# ----------------------------------

def update(value):
    """
    Recalculate the image when any slider changes.
    """

    # Read all three sliders
    slider_value = entropy_slider.val

    repulsion = repulsion_slider.val / 100
    randomness = randomness_slider.val / 100

    if slider_value < 0:

        # Convert -100 to a strength of 1.0
        strength = abs(slider_value) / 100

        modified_pixels = low_entropy(
            pixels,
            strength
        )

        transformation = "Low Entropy - Neighbor Averaging"

    elif slider_value > 0:

        # Convert +100 to a strength of 1.0
        strength = slider_value / 100

        modified_pixels = high_entropy(
            pixels,
            strength,
            repulsion=repulsion,
            randomness=randomness,
            seed=42
        )

        transformation = "High Entropy - Repulsion + Randomness"

    else:

        modified_pixels = pixels
        transformation = "Original Image"

    # Calculate measurements
    entropy = calculate_entropy(modified_pixels)
    local_difference = calculate_local_difference(
        modified_pixels
    )

    # Update the displayed image
    image_display.set_data(modified_pixels)

    # Update the title with both measurements
    title.set_text(
        f"{transformation}\n"
        f"Shannon Entropy: {entropy:.3f} bits/channel\n"
        f"Local Difference: {local_difference:.2f}"
    )

    # Redraw the figure
    fig.canvas.draw_idle()


# Connect all sliders to the update function
entropy_slider.on_changed(update)
repulsion_slider.on_changed(update)
randomness_slider.on_changed(update)


# ----------------------------------
# 5. Display the program
# ----------------------------------

plt.show()
