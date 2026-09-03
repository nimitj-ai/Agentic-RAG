import yaml
from pathlib import Path
from app.core.settings import Settings

_all__ = ["Settings", "domain_config"]

def load_domain_config():
    config_path = Path(__file__).parent.parent.parent / "config" / "domain_config.yaml"
    if config_path.exists():
        with open(config_path, "r") as f:
            return yaml.safe_load(f)
    return {}

domain_config = load_domain_config()
