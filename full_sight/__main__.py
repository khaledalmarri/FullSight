"""Run the prototype: python -m full_sight [--port 8000]"""

from __future__ import annotations

import argparse
import logging


def main() -> None:
    from .config import settings

    ap = argparse.ArgumentParser(prog="full_sight", description=__doc__)
    ap.add_argument("--host", default=settings.host)
    ap.add_argument("--port", type=int, default=settings.port)
    ap.add_argument("--reload", action="store_true")
    ap.add_argument("--log-level", default="info")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    import uvicorn

    print(f"\n  Full Sight → http://{args.host}:{args.port}\n")
    uvicorn.run(
        "full_sight.web.app:app",
        host=args.host, port=args.port,
        reload=args.reload, log_level=args.log_level,
    )


if __name__ == "__main__":
    main()
