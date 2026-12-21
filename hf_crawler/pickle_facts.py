"""Static facts about a pickle stream. Decisions only: no network, no unpickling.

`pickletools.genops` decodes opcodes without running them, so nothing in the
stream is ever executed. STACK_GLOBAL names are taken from the last two strings
pushed, which is right for normal pickles but can be fooled by memo tricks.
"""

import io
import pickletools
from dataclasses import dataclass, field

from .schema import OPCODES

DANGEROUS_MODULES = {
    "os", "posix", "nt", "subprocess", "socket", "runpy", "pty", "bdb", "pdb",
    "asyncio", "webbrowser", "pip", "importlib", "sys", "shutil", "ctypes",
    "requests", "urllib", "http", "ftplib", "smtplib", "code", "timeit",
    "commands", "multiprocessing", "marshal", "types", "operator", "functools",
}
# getattr is left out on purpose: ordinary saves use it (Ultralytics YOLO
# checkpoints, accelerate state), so alone it says nothing. It reaches code
# only through a module that is itself listed here, and it still counts as
# outside the allowlist.
DANGEROUS_BUILTINS = {
    "eval", "exec", "compile", "open", "__import__", "setattr",
    "delattr", "globals", "locals", "vars", "breakpoint", "input", "apply",
}
# Names inside a listed module that ordinary saves use and that run nothing by
# themselves. `functools.partial` only wraps another callable, and that
# callable is judged by its own import. They still count as outside the
# allowlist.
HARMLESS_ALONE = {"functools.partial", "types.SimpleNamespace"}
SAFE_BUILTINS = {
    "set", "frozenset", "dict", "list", "tuple", "int", "float", "bool", "str",
    "bytes", "bytearray", "complex", "slice", "range", "object", "long", "unicode",
}
BUILTIN_MODULES = {"builtins", "__builtin__", "__builtins__"}
ALLOWED_MODULES = {
    "torch", "numpy", "collections", "_codecs", "copyreg", "copy_reg",
    "transformers", "tokenizers", "sklearn", "scipy", "pandas", "joblib",
    "argparse", "typing", "datetime", "pathlib", "omegaconf",
    "pytorch_lightning", "lightning", "fairseq", "sentence_transformers",
    "xgboost", "lightgbm", "enum", "decimal", "uuid", "_pickle",
}
NESTED_LOADERS = {
    "pickle.loads", "pickle.load", "_pickle.loads", "_pickle.load",
    "cPickle.loads", "cPickle.load", "dill.loads", "dill.load",
    "torch.load", "joblib.load", "numpy.load", "marshal.loads",
}
STRING_OPCODES = {"SHORT_BINUNICODE", "BINUNICODE", "BINUNICODE8", "UNICODE",
                  "SHORT_BINSTRING", "BINSTRING", "STRING"}


@dataclass
class PickleFacts:
    opcode_counts: dict = field(default_factory=lambda: dict.fromkeys(OPCODES, 0))
    imports: set = field(default_factory=set)
    broken_streams: int = 0
    truncated: bool = False

    def merge(self, other):
        for name, count in other.opcode_counts.items():
            self.opcode_counts[name] += count
        self.imports |= other.imports
        self.broken_streams += other.broken_streams
        self.truncated = self.truncated or other.truncated


def is_dangerous_import(name):
    module, _, attribute = name.partition(".")
    if name in NESTED_LOADERS or name in HARMLESS_ALONE:
        return False
    if module in BUILTIN_MODULES:
        return attribute.rsplit(".", 1)[-1] in DANGEROUS_BUILTINS
    return module in DANGEROUS_MODULES


def is_allowed_import(name):
    if is_dangerous_import(name) or name in NESTED_LOADERS:
        return False
    module, _, attribute = name.partition(".")
    if module in BUILTIN_MODULES:
        return attribute in SAFE_BUILTINS
    return module in ALLOWED_MODULES


def is_nested_loader(name):
    return name in NESTED_LOADERS


def analyze_pickle_bytes(data, complete):
    """Facts for the pickles at the start of `data`.

    `complete` says whether `data` is the whole file. A parse that runs off the
    end of an incomplete buffer is "truncated" (we did not see it all), not
    "broken" (the stream itself is malformed).
    """
    facts = PickleFacts()
    buffer = io.BytesIO(data)
    first = True
    while buffer.tell() < len(data):
        if not first and not _starts_like_pickle(data, buffer.tell()):
            break
        _read_one_pickle(buffer, len(data), complete, facts)
        if facts.broken_streams or facts.truncated:
            break
        first = False
    return facts


def _starts_like_pickle(data, position):
    return data[position] == 0x80 and position + 1 < len(data) and 2 <= data[position + 1] <= 5


def _read_one_pickle(buffer, total, complete, facts):
    recent_strings = []
    try:
        for opcode, argument, _ in pickletools.genops(buffer):
            if opcode.name in facts.opcode_counts:
                facts.opcode_counts[opcode.name] += 1
            if opcode.name in STRING_OPCODES and isinstance(argument, str):
                recent_strings = (recent_strings + [argument])[-2:]
            elif opcode.name in ("GLOBAL", "INST") and isinstance(argument, str):
                facts.imports.add(".".join(argument.split(" ", 1)))
            elif opcode.name == "STACK_GLOBAL" and len(recent_strings) == 2:
                facts.imports.add(".".join(recent_strings))
    except Exception:  # genops raises many types on malformed input
        if not complete and buffer.tell() >= total:
            facts.truncated = True
        else:
            facts.broken_streams += 1
