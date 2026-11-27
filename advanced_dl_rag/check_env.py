import os
from pathlib import Path
from dotenv import load_dotenv

env_path = Path(__file__).resolve().parent / ".env"

print("File exists:", env_path.is_file())

loaded = load_dotenv(env_path, override=True)

print("Dotenv loaded:", loaded)
print("Groq key found:", bool(os.getenv("GROQ_API_KEY")))