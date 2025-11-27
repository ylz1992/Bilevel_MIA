import re
import matplotlib.pyplot as plt

def parse_and_plot_f_values(filename):
    # Read the file content
    try:
        with open(filename, 'r') as file:
            data_text = file.read()
    except FileNotFoundError:
        print(f"Error: File '{filename}' not found. Please create the file with your log data.")
        return

    # Split the text into sections based on the separator lines (======)
    # This regex matches one or more '=' characters on a new line
    sections = re.split(r'\n=+\n', data_text)

    plt.figure(figsize=(12, 8))

    # Iterate through each section found
    for i, section in enumerate(sections):
        section = section.strip()
        if not section:
            continue

        # Extract a label from the first line of the section
        lines = section.split('\n')
        # Use the first line as the label, or a default if empty
        label = lines[0].strip() if lines else f"Section {i+1}"
        # cleanup label (remove leading numbers/commas like "1, ")
        label = re.sub(r'^\d+,\s*', '', label) 

        epochs = []
        f_values = []

        # Regex to find lines starting with "Epoch" and containing "f="
        # Matches format: Epoch <number>/<total> ... f=<value>
        pattern = re.compile(r'Epoch\s+(\d+)/\d+.*f=([-\d.]+)')

        for line in lines:
            match = pattern.search(line)
            if match:
                epoch_num = int(match.group(1))
                f_val = float(match.group(2))
                epochs.append(epoch_num)
                f_values.append(f_val)

        # Plot the data if any points were found in this section
        if epochs:
            plt.plot(epochs, f_values, marker='.', label=label)

    # Formatting the plot
    plt.title("Trajectory of f values over Epochs")
    plt.xlabel("Epoch")
    plt.ylabel("f value")
    plt.legend()
    plt.grid(True, which='both', linestyle='--', linewidth=0.5)
    plt.tight_layout()
    
    # Save and show the plot
    plt.savefig("f_values_plot.png")
    plt.show()
    print("Figure saved as 'f_values_plot.png'")

# Run the function
if __name__ == "__main__":
    # specific filename
    parse_and_plot_f_values('warm_result.txt')