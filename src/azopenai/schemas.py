import yaml
from importlib import resources
from jsonschema import validate, ValidationError


def _load_yaml_schema(filename: str) -> dict:
    with resources.files("azopenai").joinpath(filename).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# Cargar schema desde el subpackage
OUTPUT_SCHEMA = _load_yaml_schema("schema.yml")["json_schema"]


def validate_output(data: dict):
    try:
        validate(instance=data, schema=OUTPUT_SCHEMA)
    except ValidationError as e:
        raise ValueError(f"Invalid output according to schema: {e.message}")
