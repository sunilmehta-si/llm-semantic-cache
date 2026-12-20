"""semcache: run the proxy, or check its settings. Settings come from SEMCACHE_* environment variables (see
semcache/config.py).

  semcache [serve] [--host H] [--port P] [--graceful-timeout S]
                                           run the proxy
  semcache version                         print the version
  semcache config                          print the settings in force (secrets shown only as set or not), check
                                           the API keys file, and exit 1 if anything would stop start-up
"""
import argparse
import json
import sys
from dataclasses import asdict

SECRETS = ("upstream_api_key", "fallback_api_key", "embed_api_key", "admin_token", "redis_password")


def show_config(env=None, out=sys.stdout) -> int:
    from .auth import ApiKeys, KeyFileError
    from .config import Settings, hide_password, unknown_variables
    try:
        s = Settings.from_env(env)
    except ValueError as e:
        print(f"error: {e}", file=out)
        return 1
    shown = {k: hide_password(v) for k, v in asdict(s).items()}
    for name in SECRETS:
        shown[name] = "(set)" if shown[name] else ""
    print(json.dumps(shown, indent=2), file=out)
    code = 0
    if s.api_keys_file:
        try:
            print(f"api keys: {len(ApiKeys(s.api_keys_file).keys)} in {s.api_keys_file}", file=out)
        except (OSError, KeyFileError) as e:
            print(f"error: {e}", file=out)
            code = 1
    for name in unknown_variables(env):
        print(f"warning: {name} is not a semcache setting and is ignored (a typo?)", file=out)
    return code


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["config"]:
        sys.exit(show_config())
    if argv[:1] in (["version"], ["--version"]):
        from . import __version__
        print(f"semcache {__version__}")
        return
    if argv[:1] == ["serve"]:
        argv = argv[1:]
    p = argparse.ArgumentParser(prog="semcache", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--graceful-timeout", type=float, default=25.0,
                   help="on SIGTERM, seconds to let requests in flight (streams included) finish (default 25)")
    a = p.parse_args(argv)
    import logging

    import uvicorn

    from .app import create_app
    from .config import unknown_variables
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for name in unknown_variables():
        logging.getLogger("semcache").warning("%s is not a semcache setting and is ignored (a typo?)", name)
    try:
        app = create_app()
    except (ValueError, OSError) as e:   # a bad setting or an unreadable keys file: one line, not a traceback
        detail = f"{e.strerror}: {e.filename}" if isinstance(e, OSError) and e.filename else str(e)
        print(f"semcache: {detail}", file=sys.stderr)
        sys.exit(2)
    uvicorn.run(app, host=a.host, port=a.port, log_level="info", timeout_graceful_shutdown=a.graceful_timeout)


if __name__ == "__main__":
    main()
