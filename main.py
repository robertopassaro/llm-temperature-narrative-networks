from mistralai import Mistral
import os
import time
import glob
import nltk
import spacy
from emoatlas import EmoScores
from dotenv import load_dotenv

load_dotenv()

# Load API keys from environment variables (MISTRAL_API_KEY_1, _2, ... or just MISTRAL_API_KEY)
API_KEYS = [v for k, v in sorted(os.environ.items()) if k.startswith("MISTRAL_API_KEY") and v]
if not API_KEYS:
    raise EnvironmentError("No Mistral API keys found. Set MISTRAL_API_KEY or MISTRAL_API_KEY_1, _2, ... in your environment or .env file.")
key_idx = 0

def get_client():
    """Instantiate Mistral client with the current API key."""
    global key_idx
    return Mistral(api_key=API_KEYS[key_idx])

# ================== CONFIGURATION ==================
MODEL = "mistral-small-latest"
TEMPERATURES = [0.001, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5]
N_COMPLETIONS = 100
SYSTEM_INSTRUCTION = (
    """Please read the following prompt carefully and adopt the perspective of a writer.
    Your task is to continue the story in any direction you choose.
    The story should be between 250 and 350 words. """
)

PROMPTS = {
    "prompt_complex": (
        """Cameron opened the door and slid inside, slowly. Her dull, colourless room welcomed
        her, looking back at her pointlessly. She sighed profoundly, throwing her bag in
        the corner. Another slow, painfully slow evening was waiting for her. She took a
        shower, trying to shake a crawling feeling of emptiness away from her body. She
        ate without any pleasure and stared blankly at the tv for some time, and ended up
        falling asleep the second her head touched the pillow. The morning after, she
        opened her eyes, already surrendered to the doom of her everyday life; but to her
        great surprise, she found herself """
    ),
    "prompt_vague": (
        """Cameron, after that very stressful day, fell asleep in her bed as usual.
        The next day she opened her eyes and, to her great surprise, found herself """
    ),
}

# Base directory for all runs
BASE_DIR = "experiment_runs"
os.makedirs(BASE_DIR, exist_ok=True)

# Scan existing outputs to resume
completed = set()
for run_idx in range(1, 11):
    for prompt_name in PROMPTS:
        out_base = os.path.join(BASE_DIR, f"run_{run_idx:02}", "data", f"mistral_{prompt_name}")
        for temp in TEMPERATURES:
            fp = os.path.join(out_base, f"{prompt_name}_{temp}.txt")
            if os.path.exists(fp):
                completed.add((run_idx, prompt_name, temp))

# Main loop with resume, key rotation, backoff, and full directory structure
for run_idx in range(1, 11):
    run_name = f"run_{run_idx:02}"
    run_dir = os.path.join(BASE_DIR, run_name)
    # Create required subfolders
    data_dir = os.path.join(run_dir, "data")
    logs_dir = os.path.join(run_dir, "logs")
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(logs_dir, exist_ok=True)

    for prompt_name, prompt_text in PROMPTS.items():
        out_dir = os.path.join(data_dir, f"mistral_{prompt_name}")
        os.makedirs(out_dir, exist_ok=True)

        for temp in TEMPERATURES:
            # Skip completed
            if (run_idx, prompt_name, temp) in completed:
                print(f"[SKIP] {run_name} {prompt_name} temp={temp} already done")
                continue

            completions = []
            while len(completions) < N_COMPLETIONS:
                batch = min(10, N_COMPLETIONS - len(completions))
                client = get_client()
                backoff = 1
                while True:
                    try:
                        response = client.chat.complete(
                            model=MODEL,
                            messages=[
                                {"role": "system", "content": SYSTEM_INSTRUCTION},
                                {"role": "user",   "content": prompt_text},
                            ],
                            temperature=temp,
                            n=batch,
                        )
                        completions.extend([c.message.content.strip() for c in response.choices])
                        break
                    except Exception as e:
                        print(f"Error (key {key_idx}) or rate limit: {e}")
                        time.sleep(backoff)
                        backoff = min(backoff * 2, 60)  # exponential backoff
                        continue

            # Save results
            file_path = os.path.join(out_dir, f"{prompt_name}_{temp}.txt")
            with open(file_path, "w", encoding="utf-8") as f:
                f.write("\n\n".join(completions))
            print(f"[{run_name}] generated {N_COMPLETIONS} texts for {prompt_name} temp={temp} → {file_path}")
            # Log this run
            with open(os.path.join(logs_dir, "generation.log"), "a", encoding="utf-8") as logf:
                logf.write(f"{run_name} {prompt_name} temp={temp}\n")



# Download NLTK resources
nltk.download('wordnet')

# Ensure spaCy has the English model
try:
    nlp = spacy.load("en_core_web_lg")
except OSError:
    print("Downloading spaCy model en_core_web_lg...")
    spacy.cli.download("en_core_web_lg")
    nlp = spacy.load("en_core_web_lg")

# Initialize EmoAtlas correctly by passing the model name string
scorer = EmoScores(spacy_model="en_core_web_lg")

# Base directory where runs are stored
BASE_DIR = "experiment_runs"

# Iterate over each run directory
for run_idx in range(1, 11):
    run_name = f"run_{run_idx:02}"
    run_dir = os.path.join(BASE_DIR, run_name)

    # Prompt types
    prompt_types = ['prompt_complex', 'prompt_vague']
    for prompt_type in prompt_types:
        in_dir = os.path.join(run_dir, "data", f"mistral_{prompt_type}")
        out_dir = os.path.join(run_dir, "data", f"emo_edges_{prompt_type}")
        os.makedirs(out_dir, exist_ok=True)

        # Process each text file
        for path in glob.glob(os.path.join(in_dir, '*.txt')):
            filename = os.path.basename(path)
            if filename.endswith('_cleaned.txt'):
                continue

            # Extract temperature
            base = os.path.splitext(filename)[0]
            parts = base.split('_')
            if len(parts) >= 3:
                temp = parts[-1]
            else:
                print(f"Skip {filename}: unable to extract temperature")
                continue

            # Read text
            with open(path, 'r', encoding='utf-8') as f:
                text = f.read()
            print(f"[{run_name}] Processing {filename} ({len(text)} bytes)...")

            # Build emotional network using the scorer instance
            try:
                network = scorer.formamentis_network(text)
                if not getattr(network, 'edges', None):
                    print(f"Warning: No edges created for {filename}")
                    continue

                # Write edge list
                out_path = os.path.join(out_dir, f'emo_edge_list_{prompt_type}_{temp}.txt')
                with open(out_path, 'w', encoding='utf-8') as outf:
                    for u, v in network.edges:
                        outf.write(f"{u}\t{v}\n")
                print(f"Written {len(network.edges)} edges for {filename} → {out_path}")

            except Exception as e:
                print(f"Error in network generation for {filename}: {e}")