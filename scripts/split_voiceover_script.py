"""Split the master voiceover script into one numbered script file per recording.

    python scripts/split_voiceover_script.py "my voice/script/complete_voiceover_scripts_modules_1_15.md"

Module m, version v (1 Emirati, 2 MSA, 3 English) becomes <3(m-1)+v>.txt beside
the master file, so module 1 is 1-3.txt, module 2 is 4-6.txt and so on; record
each as recording/<same number>.wav. Existing files are left alone, since they
may have been edited to match what was actually said.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path


def sections(master: str) -> dict[int, str]:
    out, module, current, lines = {}, None, None, []

    def flush():
        if module and current:
            out[3 * (module - 1) + current] = "\n".join(lines).strip() + "\n"

    for line in master.splitlines():
        if m := re.match(r"^##\s.*Module\s+(\d+)", line):
            flush()
            module, current, lines = int(m.group(1)), None, []
        elif m := re.match(r"^###\s+([123])\.", line):
            flush()
            current, lines = int(m.group(1)), [line]
        elif line.strip() == "---":
            flush()
            current, lines = None, []
        elif current:
            lines.append(line)
    flush()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("master", type=Path)
    args = ap.parse_args()
    found = sections(args.master.read_text(encoding="utf-8"))
    written = []
    for n, text in sorted(found.items()):
        path = args.master.parent / f"{n}.txt"
        if not path.exists():
            path.write_text(text, encoding="utf-8")
            written.append(n)
    print(f"{len(found)} sections; wrote {len(written)} new files"
          + (f" ({written[0]}-{written[-1]}.txt)" if written else ""))


if __name__ == "__main__":
    main()
