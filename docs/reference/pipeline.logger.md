# `pipeline.logger`

Source: [`pipeline/logger.py`](../../pipeline/logger.py)

logger.py — Shared logging utilities for the HomeHands pipeline.

## class `_ColourFormatter(logging.Formatter)`

_No docstring; see source for behaviour._

### `_ColourFormatter.format(self, record)`

_No docstring; see source for behaviour._

## class `Logger`

Per-session logger with optional file sink and stage timing.

### `Logger.__init__(self, name: str='pipeline', level: str='INFO', log_dir=None, verbose: bool=False)`

_No docstring; see source for behaviour._

### `Logger.stage_start(self, name: str)`

_No docstring; see source for behaviour._

### `Logger.stage_done(self, name: str)`

_No docstring; see source for behaviour._

### `Logger.flush(self)`

_No docstring; see source for behaviour._

## `get_logger(name: str='pipeline', **kwargs) -> 'Logger'`

Convenience factory — returns a configured Logger instance.
