import gensim.downloader as api
import matplotlib.pyplot as plt
from matplotlib.widgets import Button
import numpy as np

print("Loading model... (this may take a moment)")
model = api.load("glove-wiki-gigaword-50")
print("Model loaded!")

# Track the last two words and their vectors
word_history = []
vector_history = []

# Set up the plot
plt.ion()  # interactive mode
fig, ax = plt.subplots(figsize=(8, 7))
plt.subplots_adjust(bottom=0.15)  # Make room for buttons

# Add buttons
ax_button1 = plt.axes([0.1, 0.05, 0.35, 0.05])
ax_button2 = plt.axes([0.55, 0.05, 0.35, 0.05])
btn_vector_diff = Button(ax_button1, 'Show Vector Difference')
btn_dot_product = Button(ax_button2, 'Show Dot Product')

def reset_plot():
    ax.clear()
    ax.axhline(0, color='gray', linewidth=0.5)
    ax.axvline(0, color='gray', linewidth=0.5)
    ax.set_xlim(-1, 1)
    ax.set_ylim(-1, 1)
    ax.set_aspect("equal")
    ax.set_title("Word Vectors (first 2 dimensions)")
    ax.set_xlabel("Dimension 1")
    ax.set_ylabel("Dimension 2")

def show_vector_difference(event):
    if len(word_history) < 2:
        print("Need at least 2 words to show vector difference!")
        return
    
    # Get the last two vectors
    vec1 = vector_history[-2]
    vec2 = vector_history[-1]
    word1 = word_history[-2]
    word2 = word_history[-1]
    
    # Calculate difference vector (vec2 - vec1)
    diff_vec = vec2 - vec1
    x_diff, y_diff = diff_vec[0], diff_vec[1]
    
    # Draw the difference vector from vec1 to vec2
    x1, y1 = vec1[0], vec1[1]
    ax.arrow(x1, y1, x_diff, y_diff, 
             head_width=0.04, head_length=0.04, 
             fc="red", ec="red", linewidth=2, linestyle='--')
    ax.text(x1 + x_diff/2, y1 + y_diff/2, 
            f"  {word2} - {word1}", fontsize=9, color='red')
    
    print(f"\nVector difference ({word2} - {word1}):")
    print(f"  First 2 dims: [{x_diff:.4f}, {y_diff:.4f}]")
    print(f"  Magnitude: {np.linalg.norm(diff_vec):.4f}")
    
    plt.draw()

def show_dot_product(event):
    if len(word_history) < 2:
        print("Need at least 2 words to calculate dot product!")
        return
    
    # Get the last two vectors (full 50-dimensional)
    vec1 = vector_history[-2]
    vec2 = vector_history[-1]
    word1 = word_history[-2]
    word2 = word_history[-1]
    
    # Calculate dot product
    dot_prod = np.dot(vec1, vec2)
    
    # Calculate magnitudes and cosine similarity
    mag1 = np.linalg.norm(vec1)
    mag2 = np.linalg.norm(vec2)
    cos_sim = dot_prod / (mag1 * mag2)
    
    # Calculate angle
    angle_rad = np.arccos(np.clip(cos_sim, -1.0, 1.0))
    angle_deg = np.degrees(angle_rad)
    
    print(f"\n{'='*50}")
    print(f"Dot Product Analysis: '{word1}' • '{word2}'")
    print(f"{'='*50}")
    print(f"Dot product: {dot_prod:.4f}")
    print(f"Magnitude of '{word1}': {mag1:.4f}")
    print(f"Magnitude of '{word2}': {mag2:.4f}")
    print(f"Cosine similarity: {cos_sim:.4f}")
    print(f"Angle between vectors: {angle_deg:.2f}°")
    print(f"{'='*50}\n")
    
    # Add text annotation on plot
    ax.text(0.02, 0.98, 
            f"'{word1}' • '{word2}' = {dot_prod:.3f}\ncos_sim = {cos_sim:.3f}",
            transform=ax.transAxes, fontsize=10, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    plt.draw()

# Connect buttons to functions
btn_vector_diff.on_clicked(show_vector_difference)
btn_dot_product.on_clicked(show_dot_product)

reset_plot()
plt.show()

print("\nType a word to plot its vector (or type 'clear' or 'quit').")
print("After entering 2+ words, click buttons to see vector operations.\n")

while True:
    word = input("Enter word: ").strip().lower()
    
    if word == "quit":
        print("Exiting.")
        break
    
    if word == "clear":
        reset_plot()
        word_history.clear()
        vector_history.clear()
        plt.draw()
        continue
    
    if word not in model:
        print(f"'{word}' not in vocabulary.")
        continue
    
    vec = model[word]
    x, y = vec[0], vec[1]  # use dims 0 and 1 for plotting
    
    # Store word and full vector
    word_history.append(word)
    vector_history.append(vec)
    
    # Keep only last 10 words
    if len(word_history) > 10:
        word_history.pop(0)
        vector_history.pop(0)
    
    # Expand axis limits dynamically
    current_xlim = ax.get_xlim()
    current_ylim = ax.get_ylim()
    ax.set_xlim(min(current_xlim[0], x) - 0.1, max(current_xlim[1], x) + 0.1)
    ax.set_ylim(min(current_ylim[0], y) - 0.1, max(current_ylim[1], y) + 0.1)
    
    ax.arrow(0, 0, x, y, head_width=0.03, head_length=0.03, fc="blue", ec="blue")
    ax.text(x, y, "  " + word, fontsize=10)
    
    print(f"Plotted '{word}' (#{len(word_history)} in history)")
    
    plt.draw()

plt.ioff()
