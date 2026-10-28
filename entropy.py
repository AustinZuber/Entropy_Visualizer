
import numpy as np


def low_entropy(pixels, levels):
    """
    Reduce the number of possible colors in an image.

    pixels: NumPy array containing RGB values
    levels: Number of allowed intensity levels per channel
    """

    # Convert pixel values to floating point numbers
    pixels_float = pixels.astype(float)

    # Scale the original 0-255 values into a smaller range
    scaled = pixels_float / 255 * (levels - 1)

    # Round to the nearest allowed intensity level
    quantized = np.round(scaled)

    # Scale the reduced values back to 0-255
    result = quantized / (levels - 1) * 255

    # Convert back to unsigned 8-bit integers
    return result.astype(np.uint8)


def calculate_entropy(pixels):
    """
    Calculate the average Shannon entropy of the RGB channels.

    Returns:
        Average entropy in bits per channel (0 to 8).
    """

    channel_entropies = []

    # Calculate entropy separately for Red, Green, and Blue
    for channel in range(3):

        # Extract all pixel values for this channel
        values = pixels[:, :, channel]

        # Count occurrences of each possible value (0-255)
        counts = np.bincount(values.flatten(), minlength=256)

        # Convert counts into probabilities
        probabilities = counts / counts.sum()

        # Remove zero probabilities to avoid log2(0)
        probabilities = probabilities[probabilities > 0]

        # Apply Shannon's entropy formula
        entropy = -np.sum(probabilities * np.log2(probabilities))

        channel_entropies.append(entropy)

    # Return average entropy across the three color channels
    return np.mean(channel_entropies)


def high_entropy(pixels, noise_level, seed=42):
    """
    Replace a percentage of the original pixels with random RGB values.

    pixels: NumPy array containing the original image
    noise_level: Probability of replacing each pixel (0.0 to 1.0)
    seed: Controls random number generation for reproducibility

    Returns:
        A new image containing random pixel noise
    """

    # Make sure the noise level is between 0 and 1
    if not 0 <= noise_level <= 1:
        raise ValueError("noise_level must be between 0 and 1")

    # Create a reproducible random number generator
    rng = np.random.default_rng(seed)

    # Create a copy so the original image is not modified
    result = pixels.copy()

    # Get image dimensions
    height, width, channels = pixels.shape

    # Create random RGB values for every pixel
    random_pixels = rng.integers(
        0, 256,
        size=(height, width, channels),
        dtype=np.uint8
    )

    # Randomly choose which pixels to replace
    # True means the pixel will be replaced with noise
    noise_mask = rng.random((height, width)) < noise_level

    # Replace selected pixels with random RGB values
    result[noise_mask] = random_pixels[noise_mask]

    return result
