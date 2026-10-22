"""Write a CTranslate2 copy of a fine-tuned Whisper checkpoint (<checkpoint>/ct2).

    python scripts/convert_ct2.py models/whisper-large-v3-turbo-emirati

The faster_whisper backend then runs the adapted arm on the GPU with word
timings. The checkpoint itself is unchanged and still loads on the Mac.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from full_sight.asr.convert import convert_to_ct2  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint")
    ap.add_argument("--quantization", default="float16",
                    help="float16 for the GPU; int8_float16 halves memory again")
    ap.add_argument("--force", action="store_true", help="overwrite an existing conversion")
    args = ap.parse_args()
    print(convert_to_ct2(args.checkpoint, args.quantization, args.force))
