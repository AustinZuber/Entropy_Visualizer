
import numpy as np


# ----------------------------------
# 1. Calculate neighboring RGB average
# ----------------------------------

def neighbor_average(pixels):
    """
    Calculate the average RGB color of the 8 pixels
    surrounding each pixel.
    """

    # Convert to float so calculations do not overflow
    pixels = pixels.astype(float)

    # Add a 1-pixel border to handle image edges
    padded = np.pad(
        pixels,
        ((1, 1), (1, 1), (0, 0)),
        mode="edge"
    )

    height, width, channels = pixels.shape

    # Store the sum of the 8 neighboring pixels
    total = np.zeros_like(pixels)

    # Look at the 3x3 area around each pixel
    for dy in range(3):
        for dx in range(3):

            # Skip the center pixel
            if dy == 1 and dx == 1:
                continue

            total += padded[
                dy:dy + height,
                dx:dx + width
            ]

    # Divide by 8 to calculate the average
    return total / 8


# ----------------------------------
# 2. Low entropy: Neighbor averaging
# ----------------------------------

def low_entropy(pixels, strength):
    """
    Make pixels more similar to their neighbors.

    strength: 0.0 = original image
              1.0 = maximum smoothing
    """

    if not 0 <= strength <= 1:
        raise ValueError("strength must be between 0 and 1")

    if strength == 0:
        return pixels.copy()

    # Use the original image as the starting point
    result = pixels.astype(float)

    # Number of smoothing iterations
    iterations = round(strength * 100)

    # Move each pixel toward its neighboring average
    for i in range(iterations):

        average = neighbor_average(result)

        # Gradually blend the pixel with its neighbors
        result = 0.5 * result + 0.5 * average

    return np.clip(result, 0, 255).astype(np.uint8)


# ----------------------------------
# 3. High entropy: Repulsion + randomness
# ----------------------------------

def high_entropy(pixels, strength, repulsion=0.5,
                 randomness=0.5, seed=42):
    """
    Push pixels away from their neighboring colors
    while introducing random RGB variation.

    strength: Overall transformation (0.0 to 1.0)
    repulsion: Neighbor repulsion strength (0.0 to 1.0)
    randomness: Random color variation (0.0 to 1.0)
    """

    if not 0 <= strength <= 1:
        raise ValueError("strength must be between 0 and 1")

    if not 0 <= repulsion <= 1:
        raise ValueError("repulsion must be between 0 and 1")

    if not 0 <= randomness <= 1:
        raise ValueError("randomness must be between 0 and 1")

    if strength == 0:
        return pixels.copy()

    rng = np.random.default_rng(seed)

    # Convert RGB values to float
    original = pixels.astype(float)

    # Find the neighboring RGB average
    average = neighbor_average(original)

    # Direction away from neighboring colors
    difference = original - average

    # Increase differences between neighboring pixels
    repulsion_effect = repulsion * difference * 5

    # Generate random RGB changes between -255 and 255
    noise = rng.uniform(
        -255,
        255,
        size=original.shape
    )

    randomness_effect = randomness * noise

    # Combine both effects using the main entropy strength
    result = original + strength * (
        repulsion_effect + randomness_effect
    )

    # Keep RGB values within the valid range
    return np.clip(result, 0, 255).astype(np.uint8)


# ----------------------------------
# 4. Calculate Shannon entropy
# ----------------------------------

def calculate_entropy(pixels):
    """
    Calculate the average Shannon entropy of RGB channels.
    """

    channel_entropies = []

    for channel in range(3):

        values = pixels[:, :, channel]

        counts = np.bincount(
            values.flatten(),
            minlength=256
        )

        probabilities = counts / counts.sum()
        probabilities = probabilities[probabilities > 0]

        entropy = -np.sum(
            probabilities * np.log2(probabilities)
        )

        channel_entropies.append(entropy)

    return float(np.mean(channel_entropies))


# ----------------------------------
# 5. Calculate local pixel differences
# ----------------------------------

def calculate_local_difference(pixels):
    """
    Measure the average RGB difference between
    each pixel and its neighboring average.
    """

    original = pixels.astype(float)
    average = neighbor_average(original)

    difference = np.abs(original - average)

    return float(np.mean(difference))

