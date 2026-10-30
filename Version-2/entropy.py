
import numpy as np
from PIL import Image, ImageFilter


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


# ----------------------------------
# 2. Low entropy: Block averaging (Version 1)
# ----------------------------------

def low_entropy(pixels, strength):
    """
    Gradually remove image detail through spatial averaging.

    strength: 0.0 = original image
              1.0 = completely uniform image
    """

    if not 0 <= strength <= 1:
        raise ValueError("strength must be between 0 and 1")

    if strength == 0:
        return pixels.copy()

    height, width, channels = pixels.shape

    # Determine the size of each averaging block
    # Block size grows nonlinearly with strength
    max_block = max(height, width)

    block_size = max(1, round(1 + strength**3 * max_block))

    # A block size of 1 produces the original image
    # Avoid processing every pixel individually
    if block_size == 1:
        return pixels.copy()

    # Create an empty result array
    result = np.empty_like(pixels)

    # Move through the image one block at a time
    for y in range(0, height, block_size):
        for x in range(0, width, block_size):

            # Select a rectangular region of pixels
            block = pixels[
                y:min(y + block_size, height),
                x:min(x + block_size, width)
            ]

            # Calculate the average RGB color of the block
            average_color = block.mean(axis=(0, 1)).astype(np.uint8)

            # Set every pixel in this block to the average
            result[
                y:min(y + block_size, height),
                x:min(x + block_size, width)
            ] = average_color

    return result



# ----------------------------------
# 3. High entropy: Displacement + randomness
# ----------------------------------

def high_entropy(pixels, strength, displacement=0.5,
                 randomness=0.5, seed=42):
    """
    Displace pixels from their original positions
    and introduce stronger random RGB variation.

    strength: Overall transformation (0.0 to 1.0)
    displacement: Spatial displacement (0.0 to 1.0)
    randomness: Random color variation (0.0 to 1.0)
    """

    if not 0 <= strength <= 1:
        raise ValueError("strength must be between 0 and 1")

    if not 0 <= displacement <= 1:
        raise ValueError("displacement must be between 0 and 1")

    if not 0 <= randomness <= 1:
        raise ValueError("randomness must be between 0 and 1")

    if strength == 0:
        return pixels.copy()

    rng = np.random.default_rng(seed)

    height, width, channels = pixels.shape

    # ----------------------------------
    # 1. Random spatial displacement
    # ----------------------------------

    max_distance = max(height, width) * strength * (displacement ** 3)

    dx = rng.uniform(-1, 1, size=(height, width))
    dy = rng.uniform(-1, 1, size=(height, width))

    dx = np.rint(dx * max_distance).astype(int)
    dy = np.rint(dy * max_distance).astype(int)

    y, x = np.indices((height, width))

    source_x = np.clip(x + dx, 0, width - 1)
    source_y = np.clip(y + dy, 0, height - 1)

    displaced = pixels[source_y, source_x].astype(float)

    # ----------------------------------
    # 2. Stronger random RGB variation
    # ----------------------------------

    noise = rng.uniform(
        -255,
        255,
        size=pixels.shape
    )

    # Increase random RGB changes by 50%
    randomness_multiplier = 1.5

    randomness_effect = randomness * noise * randomness_multiplier

    # Combine displacement and randomness
    result = displaced + strength * randomness_effect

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
