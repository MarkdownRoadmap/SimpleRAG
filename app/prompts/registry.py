from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import ClassVar

from app.prompts.templates import ALL_TEMPLATES, PromptTemplate

logger = logging.getLogger(__name__)


class PromptRegistry:
    """Central registry for prompt templates. Supports hot-swapping via file watch."""

    _instance: ClassVar[PromptRegistry | None] = None
    _lock: ClassVar[threading.Lock] = threading.Lock()

    def __new__(cls) -> PromptRegistry:
        with cls._lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
                cls._instance._initialized = False
        return cls._instance

    def __init__(self) -> None:
        if self._initialized:
            return
        self._registry: dict[str, dict[str, PromptTemplate]] = {}
        self._override_path: Path | None = None
        self._initialized = True
        self._load_defaults()

    def _load_defaults(self) -> None:
        for template in ALL_TEMPLATES:
            self._register(template)
        logger.info("Loaded %d default prompt templates", len(ALL_TEMPLATES))

    def _register(self, template: PromptTemplate) -> None:
        self._registry.setdefault(template.name, {})[template.version] = template

    def get(self, name: str, version: str = "latest") -> PromptTemplate:
        versions = self._registry.get(name)
        if not versions:
            raise KeyError(f"No prompt template found for '{name}'")
        if version == "latest":
            latest = sorted(versions.keys())[-1]
            return versions[latest]
        if version not in versions:
            raise KeyError(f"Version '{version}' not found for template '{name}'")
        return versions[version]

    def format(
        self,
        name: str,
        version: str = "latest",
        **kwargs: str,
    ) -> tuple[str, str]:
        """Return (system_prompt, user_message) with variables filled in."""
        template = self.get(name, version)
        context = kwargs.get("context", "")
        context_block = template.context_injection.format(**kwargs) if context else ""
        user_msg = context_block + template.user_template.format(**kwargs)
        return template.system, user_msg

    def load_overrides(self, path: str | Path) -> None:
        """Load JSON override file and merge into registry. Safe to call at runtime."""
        override_path = Path(path)
        if not override_path.exists():
            logger.warning("Override file %s not found", override_path)
            return
        with open(override_path) as f:
            overrides: list[dict] = json.load(f)
        for item in overrides:
            try:
                t = PromptTemplate(**item)
                self._register(t)
                logger.info("Loaded override template %s v%s", t.name, t.version)
            except Exception as exc:
                logger.error("Failed to load override: %s — %s", item, exc)

    def watch(self, path: str | Path, interval: float = 10.0) -> None:
        """Watch an override file for changes and reload automatically."""
        import time

        override_path = Path(path)
        self._override_path = override_path

        def _watch() -> None:
            last_mtime = 0.0
            while True:
                try:
                    mtime = override_path.stat().st_mtime if override_path.exists() else 0.0
                    if mtime != last_mtime:
                        self.load_overrides(override_path)
                        last_mtime = mtime
                except Exception as exc:
                    logger.error("Prompt watch error: %s", exc)
                time.sleep(interval)

        t = threading.Thread(target=_watch, daemon=True)
        t.start()
        logger.info("Watching %s for prompt overrides every %.0fs", override_path, interval)


registry = PromptRegistry()
