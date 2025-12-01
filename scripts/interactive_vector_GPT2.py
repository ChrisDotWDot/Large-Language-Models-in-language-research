import torch
from transformers import GPT2Tokenizer, GPT2Model
import matplotlib.pyplot as plt
from matplotlib.widgets import Button
import numpy as np
from sklearn.decomposition import PCA

print("Loading GPT-2 model... (this may take a moment)")
tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
model = GPT2Model.from_pretrained('gpt2')
model.eval()
print("Model loaded!")

# Track words and their vectors
word_history = []
vector_history = []  # Full 768-dim vectors
vector_2d_history = []  # 2D projected vectors
pca = None

# Set up the plot
plt.ion()
fig, ax = plt.subplots(figsize=(9, 7))
plt.subplots_adjust(bottom=0.2) # Make room for buttons/text

# Add buttons
ax_button1 = plt.axes([0.1, 0.05, 0.35, 0.05])
ax_button2 = plt.axes([0.55, 0.05, 0.35, 0.05])
btn_vector_diff = Button(ax_button1, 'Show Vector Difference')
btn_dot_product = Button(ax_button2, 'Show Dot Product')

def get_embedding(text):
    """
    Get embedding from GPT-2. 
    Uses the LAST token's hidden state to capture the full context.
    """
    try:
        inputs = tokenizer(text, return_tensors="pt")
        with torch.no_grad():
            outputs = model(**inputs)
        
        # GPT-2 is causal. The last token contains the aggregate context.
        # shape: (batch_size, sequence_length, hidden_size)
        hidden_states = outputs.last_hidden_state
        
        # Take the last token of the first batch
        embedding = hidden_states[0, -1, :].numpy()
        return embedding
    except Exception as e:
        print(f"Error: {e}")
        return None

def update_pca():
    """
    Recompute PCA with all current embeddings.
    Includes a fix to prevent 1D flat lines when n=2.
    """
    global pca, vector_2d_history
    
    if len(vector_history) < 2:
        vector_2d_history = [[0.0, 0.0] for _ in vector_history]
        return
    
    embeddings_array = np.array(vector_history)
    pca = PCA(n_components=2)
    
    # PCA MATH FIX:
    # If we have exactly 2 points, they form a line (1D), not a plane (2D).
    # Standard PCA will make the 2nd dimension 0 (or noise), causing the flat plot.
    # We add a temporary dummy point slightly offset from the first to force a 2D plane.
    if len(vector_history) == 2:
        dummy_point = embeddings_array[0] + np.random.normal(0, 0.1, embeddings_array[0].shape)
        temp_data = np.vstack([embeddings_array, dummy_point])
        
        temp_2d = pca.fit_transform(temp_data)
        # Slice off the dummy point, keep the real ones
        vector_2d_history = temp_2d[:2].tolist()
    else:
        # Standard behavior for 3+ points
        vector_2d_history = pca.fit_transform(embeddings_array).tolist()

def draw_all_vectors():
    """Draw all word vectors from origin"""
    for word, vec_2d in zip(word_history, vector_2d_history):
        x, y = vec_2d[0], vec_2d[1]
        
        # Draw line from origin to point
        ax.plot([0, x], [0, y], 'b-', linewidth=1.5, alpha=0.6)
        
        # Add dot at the point
        ax.plot(x, y, 'o', color='blue', markersize=6)
        
        # Add label with slight offset
        ax.text(x, y, "  " + word, fontsize=11, color='black', fontweight='bold')

def reset_and_redraw():
    """Clear plot and redraw everything"""
    ax.clear()
    ax.axhline(0, color='gray', linewidth=0.5, alpha=0.5)
    ax.axvline(0, color='gray', linewidth=0.5, alpha=0.5)
    ax.grid(True, alpha=0.3)
    
    # We remove 'equal' aspect if we only have 2 points to ensure 
    # the Y-axis doesn't look collapsed if the variation is small.
    # But generally, for vectors, equal aspect is better for geometry.
    ax.set_aspect("equal")
    
    ax.set_title("GPT-2 Word Embeddings (Last Token Context)", fontsize=14)
    ax.set_xlabel("Principal Component 1")
    ax.set_ylabel("Principal Component 2")
    
    # Calculate proper limits
    if vector_2d_history:
        coords = np.array(vector_2d_history)
        
        # Include origin in the bounds calculation
        all_x = np.append(coords[:, 0], 0)
        all_y = np.append(coords[:, 1], 0)
        
        # Add margin
        x_span = all_x.max() - all_x.min()
        y_span = all_y.max() - all_y.min()
        margin_x = x_span * 0.2 if x_span > 0 else 1.0
        margin_y = y_span * 0.2 if y_span > 0 else 1.0
        
        ax.set_xlim(all_x.min() - margin_x, all_x.max() + margin_x)
        ax.set_ylim(all_y.min() - margin_y, all_y.max() + margin_y)
    else:
        ax.set_xlim(-1, 1)
        ax.set_ylim(-1, 1)
    
    draw_all_vectors()

def show_vector_difference(event):
    if len(word_history) < 2:
        print("Need at least 2 words!")
        return
    
    # Get last two
    vec1_2d = np.array(vector_2d_history[-2])
    vec2_2d = np.array(vector_2d_history[-1])
    vec1 = vector_history[-2]
    vec2 = vector_history[-1]
    word1 = word_history[-2]
    word2 = word_history[-1]
    
    reset_and_redraw()
    
    # Draw difference vector
    x1, y1 = vec1_2d[0], vec1_2d[1]
    x2, y2 = vec2_2d[0], vec2_2d[1]
    
    # Draw red dashed line representing the subtraction
    ax.plot([x1, x2], [y1, y2], 'r--', linewidth=2, alpha=0.9)
    
    # Arrow head
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="->", color='red', lw=2, ls='--'))
    
    # Label
    mid_x, mid_y = (x1 + x2) / 2, (y1 + y2) / 2
    ax.text(mid_x, mid_y, f"\nDistance", 
            fontsize=9, color='red', ha='center', va='center')
    
    # Stats
    diff_vec = vec2 - vec1
    dist = np.linalg.norm(diff_vec)
    print(f"\n--- Difference: '{word2}' - '{word1}' ---")
    print(f"Euclidean Distance (768-dim): {dist:.4f}")
    
    plt.draw()

def show_dot_product(event):
    if len(word_history) < 2:
        print("Need at least 2 words!")
        return
    
    vec1 = vector_history[-2]
    vec2 = vector_history[-1]
    word1 = word_history[-2]
    word2 = word_history[-1]
    
    reset_and_redraw()
    
    # Calculate metrics
    dot_prod = np.dot(vec1, vec2)
    mag1 = np.linalg.norm(vec1)
    mag2 = np.linalg.norm(vec2)
    cos_sim = dot_prod / (mag1 * mag2)
    angle_deg = np.degrees(np.arccos(np.clip(cos_sim, -1.0, 1.0)))
    
    print(f"\n--- Similarity: '{word1}' vs '{word2}' ---")
    print(f"Cosine Similarity: {cos_sim:.4f}")
    print(f"Angle: {angle_deg:.2f}°")
    
    # Add text box to plot
    info_text = (f"'{word1}' • '{word2}'\n"
                 f"Cos Sim: {cos_sim:.3f}\n"
                 f"Angle: {angle_deg:.1f}°")
    
    ax.text(0.05, 0.95, info_text, transform=ax.transAxes, fontsize=10,
            verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.draw()

# Connect buttons
btn_vector_diff.on_clicked(show_vector_difference)
btn_dot_product.on_clicked(show_dot_product)

# Initial plot
reset_and_redraw()
plt.show()

print("\n" + "="*60)
print("VISUALIZATION TIP:")
print("To see a proper 2D map, try entering 2-3 unrelated anchor words first")
print("to 'stretch' the canvas, then enter your comparison words.")
print("Example sequence: 'apple', 'car', 'river bank', 'money bank'")
print("="*60 + "\n")

while True:
    text = input("Enter word/phrase (or 'clear', 'quit'): ").strip()
    
    if text == "quit":
        break
    
    if text == "clear":
        word_history.clear()
        vector_history.clear()
        vector_2d_history.clear()
        pca = None
        reset_and_redraw()
        plt.draw()
        print("Cleared!")
        continue
    
    if not text:
        continue
    
    # Get embedding
    vec = get_embedding(text)
    
    if vec is None:
        continue
    
    word_history.append(text)
    vector_history.append(vec)
    
    # Keep history manageable
    if len(word_history) > 12:
        word_history.pop(0)
        vector_history.pop(0)
    
    update_pca()
    reset_and_redraw()
    
    print(f"Added: '{text}'")
    plt.draw()
    plt.pause(0.1) # Brief pause to ensure GUI updates

plt.ioff()
