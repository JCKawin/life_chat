import threading
import tkinter as tk

import customtkinter as ctk
from langchain.llms import LlamaCpp

print("Loading model... please wait...")
verbose = False
llm = LlamaCpp(
    model_path="/home/chris/MODELS/synthia-7b-v2.0-16k.Q4_K_M.gguf",
    n_ctx=4096,
    n_gpu_layers=32,
    n_batch=1024,
    f16_kv=True,
    verbose=verbose,
)
print("Model loaded successfully!")


root = CTk()

width = root.winfo_screenwidth()
height = root.winfo_screenheight()

mp = width * height / (1024 * 1024)
root.title("Chat imitator")

resolutions = [
    (33.2, "7680x4320"),
    (8.3, "3840x2160"),
    (3.7, "2560x1440"),
    (2.1, "1920x1080"),
    (1.0, "1280x720"),
    (0.8, "1024x768"),
    (0.5, "800x600"),
    (0.3, "640x480"),
]

for i in resolutions:
    if mp > i[0]:
        resolution = i[1]
        break
else:
    resolution = resolutions[0][1]
root.geometry(resolution)


def append_to_chat(sender, message):
    """Safely handles CTkTextbox strings."""
    message_history.configure(state="normal")
    message_history.insert(tk.END, f"{sender}: {message}\n\n")
    message_history.configure(state="disabled")
    message_history.see(tk.END)  # CustomTkinter uses .see() instead of .yview()


def send_message(event=None):
    question = message_entry.get().strip()
    if not question:
        return

    if question.lower() == "stop":
        root.quit()
        sys.exit(0)

    append_to_chat("You", question)
    message_entry.delete(0, tk.END)

    # Disable inputs using CTk state naming conventions
    send_button.configure(state="disabled")
    message_entry.configure(state="disabled")
    append_to_chat("AI", "Thinking...")

    # Start your background LLM thread here...
    llm_thread = threading.Thread(target=run_llm_background, args=(question,))
    llm_thread.daemon = True
    llm_thread.start()


def display_response(response_text):
    """Brings inputs back to life."""
    message_history.configure(state="normal")
    message_history.delete("end - 3 lines", tk.END)
    message_history.configure(state="disabled")

    append_to_chat("AI", response_text)

    # Re-enable standard CustomTkinter inputs
    send_button.configure(state="normal")
    message_entry.configure(state="normal")
    message_entry.focus()


resolution = tuple(map(int, resolution.split("x")))

message_history = CTkTextbox(
    root, wrap=tk.WORD, width=resolution[0] * 2 / 3, height=resolution[1] * 2 / 3
)


message_history = ctk.CTkTextbox(root, wrap=tk.WORD, width=int(resolution[0] * 2 / 3))
message_history.grid(row=0, column=1, columnspan=2, padx=10, pady=10, sticky="nsew")
message_history.configure(state="disabled")


message_entry = ctk.CTkEntry(root, width=int(resolution[0] * 2 / 3 - 250))
message_entry.grid(row=1, column=1, padx=10, pady=10, sticky="ew")


send_button = ctk.CTkButton(root, text="Send", command=send_message)
send_button.grid(row=1, column=2, padx=10, pady=10, sticky="e")
message_entry.bind("<Return>", send_message)


root.mainloop()
