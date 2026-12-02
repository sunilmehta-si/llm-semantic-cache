"""semcache: run the proxy. Settings come from SEMCACHE_* environment variables (see semcache/config.py)."""
import argparse


def main():
    p = argparse.ArgumentParser(prog="semcache", description=__doc__)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8080)
    a = p.parse_args()
    import uvicorn

    from .app import create_app
    uvicorn.run(create_app(), host=a.host, port=a.port, log_level="info")


if __name__ == "__main__":
    main()
