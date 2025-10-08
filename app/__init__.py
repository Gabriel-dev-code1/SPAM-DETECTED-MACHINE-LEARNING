from flask import Flask
from pathlib import Path


def create_app() -> Flask:
    app = Flask(__name__)

    base_dir = Path(__file__).resolve().parent.parent
    app.config["ARTIFACTS_DIR"] = str(base_dir / "artifacts")

    Path(app.config["ARTIFACTS_DIR"]).mkdir(parents=True, exist_ok=True)

    from .routes import bp as main_bp  # type: ignore
    app.register_blueprint(main_bp)

    return app
