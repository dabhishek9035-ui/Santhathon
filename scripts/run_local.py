"""Serve the built scanner and its prediction API on one loopback address."""

from pathlib import Path

from flask import send_from_directory

from backend.app import create_app


def main() -> None:
    dist = Path(__file__).resolve().parents[1] / "frontend" / "dist"
    if not (dist / "index.html").is_file():
        raise SystemExit("Build the frontend first with npm --prefix frontend run build.")
    app = create_app()

    @app.get("/")
    def index():
        return send_from_directory(dist, "index.html")

    @app.get("/<path:filename>")
    def asset(filename: str):
        return send_from_directory(dist, filename)

    app.run(host="127.0.0.1", port=8765, debug=False, use_reloader=False)


if __name__ == "__main__":
    main()
