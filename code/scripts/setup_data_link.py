"""Connect the existing project data directory to the code workspace."""
from pathlib import Path
import os
import subprocess


def main():
    code = Path(__file__).resolve().parents[1]
    target = code.parent / "data"
    link = code / "data"
    if not target.is_dir():
        raise FileNotFoundError(target)
    if link.exists():
        if link.resolve() != target.resolve():
            raise RuntimeError(f"Existing {link} does not point to {target}")
        print("Data link is ready.")
        return
    if os.name == "nt":
        subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], check=True)
    else:
        link.symlink_to(Path("..") / "data", target_is_directory=True)
    print("Data link created.")


if __name__ == "__main__":
    main()
