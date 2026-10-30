
from pathlib import Path

from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button

from entropy import (
    low_entropy,
    high_entropy,
    calculate_entropy,
    calculate_local_difference
)


# ----------------------------------
# 1. Locate the images
# ----------------------------------

# Find the project folder automatically
project_folder = Path(__file__).resolve().parent.parent
image_folder = project_folder / "images"

# Paintings available in the gallery
paintings = {
    "Mona Lisa": "MonaLisa",
    "The Card Players": "CardPlayers",
    "The Last Supper": "LastSupper"
}


def normalize_name(name):
    """Remove spaces and punctuation for filename matching."""
    return "".join(char.lower() for char in name if char.isalnum())


def find_images():
    """Find the three paintings inside the images folder."""

    if not image_folder.is_dir():
        raise FileNotFoundError(
            f"Images folder not found: {image_folder}"
        )

    image_files = [
        file for file in image_folder.iterdir()
        if file.suffix.lower() in (
            ".jpg", ".jpeg", ".png", ".webp", ".bmp"
        )
    ]

    found_images = {}

    for title, search_name in paintings.items():

        for file in image_files:
            if normalize_name(search_name) in normalize_name(file.stem):
                found_images[title] = file
                break

        if title not in found_images:
            raise FileNotFoundError(
                f"Could not find {title} in {image_folder}\n"
                f"Available files: {[file.name for file in image_files]}"
            )

    return found_images


image_paths = find_images()


# ----------------------------------
# 2. Create the application window
# ----------------------------------

fig = plt.figure(figsize=(12, 8))

fig.canvas.manager.set_window_title("Entropy Visualizer - Version 2")

# Keep references to buttons and sliders
widgets = []

# Tracks which screen is currently displayed
current_screen = "gallery"

# Maps gallery image axes to painting names
gallery_axes = {}


# ----------------------------------
# 3. Image selection screen
# ----------------------------------

def show_gallery():
    """
    Display all three paintings and let the
    user choose which one to visualize.
    """

    global current_screen, widgets, gallery_axes

    current_screen = "gallery"

    # Clear the previous screen
    fig.clear()

    widgets = []
    gallery_axes = {}

    fig.suptitle(
        "Entropy Visualizer",
        fontsize=22,
        fontweight="bold",
        y=0.95
    )

    fig.text(
        0.5, 0.87,
        "Select a painting to explore its entropy",
        ha="center",
        fontsize=12
    )

    # Display three paintings side by side
    for index, (title, path) in enumerate(image_paths.items()):

        # Horizontal position of each painting
        x_position = 0.04 + index * 0.32

        # Create an image display area
        ax = fig.add_axes((
            x_position,
            0.27,
            0.28,
            0.52
        ))

        # Load a preview of the painting
        image = Image.open(path).convert("RGB")
        image.thumbnail((450, 450))

        ax.imshow(image)
        ax.set_title(title, fontsize=13, pad=12)
        ax.axis("off")

        # Allow the painting itself to be clicked
        gallery_axes[ax] = title

        # Add a selection button below the painting
        button_ax = fig.add_axes((
            x_position + 0.04,
            0.15,
            0.20,
            0.055
        ))

        select_button = Button(
            button_ax,
            "Select Painting"
        )

        # Capture the correct painting for each button
        select_button.on_clicked(
            lambda event, selected=title: show_visualizer(selected)
        )

        widgets.append(select_button)

    fig.canvas.draw_idle()


# ----------------------------------
# 4. Detect clicks on gallery images
# ----------------------------------

def on_image_click(event):
    """
    Allow users to click directly on a painting
    instead of using the selection button.
    """

    if current_screen != "gallery":
        return

    if event.inaxes in gallery_axes:

        selected = gallery_axes[event.inaxes]

        show_visualizer(selected)


# ----------------------------------
# 5. Entropy visualization screen
# ----------------------------------

def show_visualizer(painting_name):
    """
    Display the selected image with the
    entropy transformation sliders.
    """

    global current_screen, widgets

    current_screen = "visualizer"

    fig.clear()
    widgets = []

    # Load the selected painting
    image_path = image_paths[painting_name]

    image = Image.open(image_path).convert("RGB")
    image.thumbnail((750, 750))

    pixels = np.array(image)

    # Original measurements
    original_entropy = calculate_entropy(pixels)
    original_difference = calculate_local_difference(pixels)

    # ----------------------------------
    # Display the painting
    # ----------------------------------

    ax = fig.add_axes((0.15, 0.25, 0.70, 0.58))

    image_display = ax.imshow(pixels)
    ax.axis("off")

    title = ax.set_title(
        f"{painting_name} - Original Image\n"
        f"Shannon Entropy: {original_entropy:.3f} bits/channel\n"
        f"Local Difference: {original_difference:.2f}",
        fontsize=12,
        pad=15
    )

    # ----------------------------------
    # Back to gallery button
    # ----------------------------------

    back_axes = fig.add_axes((0.03, 0.92, 0.17, 0.055))

    back_button = Button(
        back_axes,
        "Back to Gallery"
    )

    back_button.on_clicked(
        lambda event: show_gallery()
    )

    widgets.append(back_button)

    # ----------------------------------
    # Create the sliders
    # ----------------------------------

    entropy_axes = fig.add_axes((0.20, 0.17, 0.65, 0.025))

    entropy_slider = Slider(
        ax=entropy_axes,
        label="Transformation",
        valmin=-100,
        valmax=100,
        valinit=0,
        valstep=1
    )

    displacement_axes = fig.add_axes((0.20, 0.11, 0.65, 0.025))

    displacement_slider = Slider(
        ax=displacement_axes,
        label="Displacement",
        valmin=0,
        valmax=100,
        valinit=50,
        valstep=1
    )

    randomness_axes = fig.add_axes((0.20, 0.05, 0.65, 0.025))

    randomness_slider = Slider(
        ax=randomness_axes,
        label="Randomness",
        valmin=0,
        valmax=100,
        valinit=50,
        valstep=1
    )

    widgets.extend([
        entropy_slider,
        displacement_slider,
        randomness_slider
    ])

    # ----------------------------------
    # Update the selected painting
    # ----------------------------------

    def update(value):
        """
        Apply entropy transformations whenever
        a slider changes.
        """

        slider_value = entropy_slider.val

        displacement = displacement_slider.val / 100
        randomness = randomness_slider.val / 100

        if slider_value < 0:

            strength = abs(slider_value) / 100

            modified_pixels = low_entropy(
                pixels,
                strength
            )

            transformation = "Low Entropy"

        elif slider_value > 0:

            strength = slider_value / 100

            modified_pixels = high_entropy(
                pixels,
                strength,
                displacement=displacement,
                randomness=randomness,
                seed=42
            )

            transformation = "High Entropy"

        else:

            modified_pixels = pixels
            transformation = "Original Image"

        # Calculate measurements
        entropy = calculate_entropy(modified_pixels)

        local_difference = calculate_local_difference(
            modified_pixels
        )

        # Update the displayed painting
        image_display.set_data(modified_pixels)

        title.set_text(
            f"{painting_name} - {transformation}\n"
            f"Shannon Entropy: {entropy:.3f} bits/channel\n"
            f"Local Difference: {local_difference:.2f}"
        )

        fig.canvas.draw_idle()

    # Connect sliders to update function
    entropy_slider.on_changed(update)
    displacement_slider.on_changed(update)
    randomness_slider.on_changed(update)

    fig.canvas.draw_idle()


# ----------------------------------
# 6. Start the application
# ----------------------------------

# Detect clicks on gallery paintings
fig.canvas.mpl_connect(
    "button_press_event",
    on_image_click
)

# Open the gallery when the program starts
show_gallery()

plt.show()
