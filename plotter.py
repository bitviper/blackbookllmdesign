import re
import matplotlib.pyplot as plt
import os
import argparse

def plot_training_telemetry(log_file_path, title="Training Telemetry", output_filename="training_plot.png"):
    if not os.path.exists(log_file_path):
        print(f"Error: Could not find log file at {log_file_path}")
        return

    telemetry_data = {} # Map step -> (val_loss, em)

    # Regex to extract the specific telemetry from the SparkAuditor TSV format
    log_pattern = re.compile(r"step=\s*(\d+).*?val=([\d\.]+).*?em=([\d\.]+)")

    print(f"Parsing {log_file_path}...")
    
    last_step = -1
    with open(log_file_path, "r", encoding="utf-8") as f:
        for line in f:
            match = log_pattern.search(line)
            if match:
                step = int(match.group(1))
                val_loss = float(match.group(2))
                em = float(match.group(3))
                
                if step <= last_step:
                    keys_to_delete = [k for k in telemetry_data.keys() if k >= step]
                    for k in keys_to_delete:
                        del telemetry_data[k]
                        
                telemetry_data[step] = (val_loss, em)
                last_step = step

    if not telemetry_data:
        print("No valid telemetry found in the log file.")
        return

    # Sort the data by step to handle restarts and overlapping checkpoints
    sorted_steps = sorted(telemetry_data.keys())
    steps = sorted_steps
    val_losses = [telemetry_data[s][0] for s in sorted_steps]
    em_accs = [telemetry_data[s][1] for s in sorted_steps]

    print(f"Successfully extracted {len(steps)} data points.")

    # ---------------------------------------------------------
    # PLOTTING THE PHASE CHANGE
    # ---------------------------------------------------------
    plt.style.use('dark_background')
    fig, ax1 = plt.subplots(figsize=(12, 6), dpi=120)

    # Axis 1: Validation Loss (Red)
    color1 = '#ff4c4c'
    ax1.set_xlabel('Training Steps', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Cross-Entropy Validation Loss', color=color1, fontsize=12, fontweight='bold')
    line1, = ax1.plot(steps, val_losses, color=color1, alpha=0.8, linewidth=1.5, label='Validation Loss')
    ax1.tick_params(axis='y', labelcolor=color1)
    ax1.grid(True, linestyle='--', alpha=0.3)

    # Axis 2: Exact Match Accuracy (Cyan)
    ax2 = ax1.twinx()  
    color2 = '#00e5ff'
    ax2.set_ylabel('Exact Match (%)', color=color2, fontsize=12, fontweight='bold')
    line2, = ax2.plot(steps, em_accs, color=color2, alpha=0.8, linewidth=1.5, label='Exact Match Accuracy')
    ax2.tick_params(axis='y', labelcolor=color2)
    ax2.set_ylim(-5, 105) # Pin accuracy from 0 to 100%

    # Mark Curriculum Transitions (Removed for stem separation as it's not a multi-stage curriculum)
    # Formatting and Legends
    plt.title(title, fontsize=14, fontweight='bold', pad=15)
    
    # Combine legends from both axes
    lines = [line1, line2]
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=False)

    plt.tight_layout()
    
    # Save the figure for the textbook
    plt.savefig(output_filename, dpi=300, bbox_inches='tight')
    print(f"Plot successfully saved as {output_filename}")
    # plt.show() # Disabled for automated server execution

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Plot training telemetry from a TSV log.")
    parser.add_argument("log_path", help="Path to the .log or .tsv file")
    parser.add_argument("--title", default="Training Telemetry", help="Title of the plot")
    parser.add_argument("--output", default="training_plot.png", help="Output filename")
    args = parser.parse_args()
    
    plot_training_telemetry(args.log_path, title=args.title, output_filename=args.output)