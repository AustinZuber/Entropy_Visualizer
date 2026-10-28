
import numpy as np


def low_entropy(pixels, levels):
    """
    Reduce the number of possible RGB intensities.

    levels: Number of allowed values per color channel.
    """

    if not 2 <= levels <= 256:
        raise ValueError("levels must be between 2 and 256")

    # Convert pixel values to floating point
    pixels_float = pixels.astype(float)

    # Map pixel values to a reduced range
    scaled = pixels_float / 255 * (levels - 1)

    # Round to nearest allowed intensity
    quantized = np.round(scaled)

    # Convert back to the original 0-255 range
    result = quantized / (levels - 1) * 255

    return result.astype(np.uint8)



def low_entropy_strength(pixels, strength):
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


def high_entropy(pixels, noise_level, seed=42):
    """
    Replace a percentage of pixels with random RGB values.

    noise_level: 0.0 to 1.0
    """

    if not 0 <= noise_level <= 1:
        raise ValueError("noise_level must be between 0 and 1")

    rng = np.random.default_rng(seed)

    result = pixels.copy()

    height, width, channels = pixels.shape

    # Generate random RGB pixels
    random_pixels = rng.integers(
        0,
        256,
        size=(height, width, channels),
        dtype=np.uint8
    )

    # Decide which pixels to replace
    noise_mask = rng.random((height, width)) < noise_level

    result[noise_mask] = random_pixels[noise_mask]

    return result


def calculate_entropy(pixels):
    """
    Calculate the average Shannon entropy of RGB channels.
    """

    channel_entropies = []

    for channel in range(3):

        # Extract values from a single color channel
        values = pixels[:, :, channel]

        # Count occurrences of each intensity
        counts = np.bincount(values.flatten(), minlength=256)

        # Calculate probabilities
        probabilities = counts / counts.sum()

        # Remove zero probabilities
        probabilities = probabilities[probabilities > 0]

        # Shannon entropy formula
        entropy = -np.sum(probabilities * np.log2(probabilities))

        channel_entropies.append(entropy)

    return float(np.mean(channel_entropies))
