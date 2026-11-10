import os

OUT = "project_dump.txt"
EXTS = (".py", ".toml", ".yaml", ".yml", ".md", ".jsonl")
NAMES = (".env.example", ".gitignore")
SKIP_DIRS = {".git", ".venv", "venv", "__pycache__", "data",
             ".pytest_cache", ".ruff_cache", ".mypy_cache", "node_modules"}

with open(OUT, "w", encoding="utf-8") as out:
    for dirpath, dirnames, filenames in os.walk("."):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for fn in sorted(filenames):
            if fn == ".env":          # never include secrets
                continue
            if fn.endswith(EXTS) or fn in NAMES:
                path = os.path.join(dirpath, fn)
                out.write(f"===== FILE: {path} =====\n")
                try:
                    with open(path, "r", encoding="utf-8") as f:
                        out.write(f.read())
                except Exception as e:
                    out.write(f"[could not read: {e}]")
                out.write("\n\n")

print(f"Wrote {OUT}")