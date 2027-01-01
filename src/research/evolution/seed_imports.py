"""Read-only strategy imports. No imported config is installed, even temporarily."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import yaml


class _StrategyLoader(yaml.SafeLoader):
    """SafeLoader normally accepts duplicate keys, silently losing overrides."""

    def construct_mapping(self, node, deep=False):
        data = super().construct_mapping(node, deep=deep)
        if len(data) != len(node.value):
            raise ValueError("Duplicate YAML key")
        return data

    def compose_node(self, parent, index):
        if self.check_event(yaml.AliasEvent):
            raise ValueError("YAML aliases are unsupported in founder files")
        return super().compose_node(parent, index)


def _paths(files):
    if not isinstance(files, list):
        raise ValueError("files must be a list of YAML files or directories")
    for item in files:
        if not isinstance(item, (str, Path)) or not str(item).strip():
            raise ValueError("Invalid founder path")
        path = Path(item).expanduser().absolute()
        suffixes = {".yaml", ".yml"}
        paths = (
            sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() in suffixes)
            if path.is_dir()
            else [path]
        )
        if not paths:
            raise ValueError(f"No YAML strategies in {path}")
        for p in paths:
            if p.suffix.lower() not in suffixes or not p.is_file():
                raise ValueError(f"Expected a YAML strategy file: {p}")
            yield p


def _overrides(data, baseline, space):
    """Walk the actual YAML schema, including literal dotted keys inside tuning."""
    from tuning.genetic.run import key

    genes = {}
    outside = []
    disabled = []

    def walk(node, base, prefix):
        for field, value in node.items():
            name = f"{prefix}.{field}" if prefix else str(field)
            if name in space:
                if name in genes:
                    raise ValueError(f"Duplicate field {name}")
                genes[name] = value
                continue
            if field not in base:
                raise ValueError(f"Unknown configuration field: {name}")
            old = base[field]
            if isinstance(old, dict) and isinstance(value, dict):
                walk(value, old, name)
                continue
            if type(old) is not type(value) and not (type(old) is float and type(value) is int):
                raise ValueError(f"Invalid type for {name}")
            if type(value) is float and not math.isfinite(value):
                raise ValueError(f"Invalid number for {name}")
            if key(old) != key(value):
                # Record paths only: never persist unrelated config values or secrets.
                # Research exports explicitly turn off both write permissions.
                # These restrictions aren't strategy edits or permission grants.
                if name in ("auto_approve", "ui.allow_config_writes") and value is False:
                    disabled.append(name)
                else:
                    outside.append(name)

    walk(data, baseline, "")
    return genes, sorted(outside), sorted(disabled)


def _read(path, baseline, space):
    from core.paths import CONFIG_FILE
    from research.v4_base import token

    raw = path.read_bytes()
    try:
        data = yaml.load(raw, Loader=_StrategyLoader)
    except (yaml.YAMLError, UnicodeError, RecursionError):
        raise ValueError("Invalid or unsafe YAML document") from None
    if not isinstance(data, dict):
        raise ValueError("Strategy must be a YAML mapping")
    name = data.pop("name", path.stem)
    tags = data.pop("tags", [])
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Expected a nonempty founder name")
    if not isinstance(tags, list) or not all(isinstance(t, str) and t.strip() for t in tags):
        raise ValueError("Expected a list of nonempty tag strings")
    if data.keys() == {"genes"}:
        genes = data["genes"]
        outside = []
        disabled = []
        if not isinstance(genes, dict) or genes.keys() - space.keys():
            raise ValueError("Unknown or invalid genome fields")
    else:
        if data.keys() == {"config"}:
            data = data["config"]
        if not isinstance(data, dict) or not data:
            raise ValueError("Expected a nonempty strategy mapping")
        genes, outside, disabled = _overrides(data, baseline, space)
        if any(v is None for v in genes.values()):
            raise ValueError("YAML settings cannot be null; omit inherited settings")
    return dict(
        name=name.strip(),
        tags=tags,
        source="manual",
        genes=genes,
        file=str(path),
        fileHash=hashlib.sha256(raw).hexdigest(),
        baseline=str(CONFIG_FILE),
        baselineId=token(baseline),
        outside=outside,
        disabledPermissions=disabled,
    )


def manual(files, space):
    from config.manager import ConfigManager

    if files == []:
        return []
    # Detached native loader honors DAILY_INVESTOR_CONFIG; never reload the singleton.
    rows = []
    try:
        baseline = ConfigManager()._raw
        for path in _paths(files):
            try:
                rows.append(_read(path, baseline, space))
            except ValueError as exc:
                raise ValueError(f"{path}: {exc}") from exc
    except (OSError, RuntimeError, TypeError, OverflowError) as exc:
        raise ValueError("Unable to read or validate founder YAML") from exc
    return rows
