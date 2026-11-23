import os


def log(text):
    if os.getenv("DEBUG")=="True":
        print(f"  \033[92mDEBUG:\033[0m \033[90m{text}\033[0m")