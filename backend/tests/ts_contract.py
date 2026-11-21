"""Check live API payloads against the TypeScript types the front end is written against.

The front end reads every response through the interfaces in
``frontend/src/api/types.ts``. If a field is renamed, dropped or retyped on the
server, the page breaks at run time and the compiler cannot warn about it,
because JSON is parsed, not compiled. This module closes that gap. It reads the
interface declarations, then walks a real payload and lists every place where
the payload and the declared type disagree: a missing required field, a value of
the wrong kind, a literal outside its allowed set, or a field the type does not
declare (which usually means the type is out of date).

Only the small part of TypeScript that ``types.ts`` uses is understood:
interfaces (with ``extends``), type aliases, unions, string and boolean
literals, ``T[]``, ``Record<string, T>``, optional fields and inline object types.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

TYPES_FILE = Path(__file__).resolve().parents[2] / "frontend" / "src" / "api" / "types.ts"

_TOKEN = re.compile(r'\s*(?:(?P<string>"[^"]*")|(?P<ident>[A-Za-z_][A-Za-z0-9_]*)|(?P<punct>[{}()<>\[\]|:;,?=]))')
_COMMENTS = re.compile(r"/\*.*?\*/|//[^\n]*", re.DOTALL)


@dataclass(frozen=True)
class Ref:
    """A reference to a named type (an interface, an alias, or a built-in such as ``number``)."""

    name: str
    args: tuple[Any, ...] = ()


@dataclass(frozen=True)
class Literal:
    """A string or boolean literal type such as ``"capacity"`` or ``true``."""

    value: Any


@dataclass(frozen=True)
class ArrayOf:
    """``T[]``."""

    item: Any


@dataclass(frozen=True)
class Union:
    """``A | B | C``."""

    members: tuple[Any, ...]


@dataclass(frozen=True)
class ObjectType:
    """An object type: required and optional fields, plus the interfaces it extends."""

    fields: dict[str, tuple[Any, bool]]
    extends: tuple[str, ...] = ()


def _tokenise(source: str) -> list[str]:
    """Split TypeScript source (comments removed) into identifiers, string literals and punctuation."""
    text = _COMMENTS.sub("", source)
    tokens: list[str] = []
    position = 0
    while position < len(text):
        if not text[position:].strip():
            break
        match = _TOKEN.match(text, position)
        if match is None:
            raise ValueError(f"cannot tokenise near {text[position:position + 30]!r}")
        tokens.append(match.group(match.lastgroup))
        position = match.end()
    return tokens


class _Parser:
    """Recursive-descent parser for the type expressions and declarations in ``types.ts``."""

    def __init__(self, tokens: list[str]) -> None:
        self.tokens = tokens
        self.i = 0

    def peek(self) -> str | None:
        return self.tokens[self.i] if self.i < len(self.tokens) else None

    def take(self, expected: str | None = None) -> str:
        token = self.peek()
        if token is None or (expected is not None and token != expected):
            raise ValueError(f"expected {expected!r}, found {token!r} at token {self.i}")
        self.i += 1
        return token

    def declarations(self) -> dict[str, Any]:
        """Parse every ``export interface`` and ``export type`` into ``{name: type}``."""
        found: dict[str, Any] = {}
        while self.peek() is not None:
            self.take("export")
            kind = self.take()
            name = self.take()
            if kind == "interface":
                extends: list[str] = []
                if self.peek() == "extends":
                    self.take()
                    extends.append(self.take())
                    while self.peek() == ",":
                        self.take()
                        extends.append(self.take())
                found[name] = ObjectType(self.members(), tuple(extends))
            elif kind == "type":
                self.take("=")
                found[name] = self.union()
                if self.peek() == ";":
                    self.take()
            else:
                raise ValueError(f"unsupported declaration {kind!r}")
        return found

    def members(self) -> dict[str, tuple[Any, bool]]:
        """Parse ``{ name?: type; ... }`` into ``{name: (type, optional)}``."""
        self.take("{")
        fields: dict[str, tuple[Any, bool]] = {}
        while self.peek() != "}":
            name = self.take().strip('"')
            optional = self.peek() == "?"
            if optional:
                self.take()
            self.take(":")
            fields[name] = (self.union(), optional)
            if self.peek() in (";", ","):
                self.take()
        self.take("}")
        return fields

    def union(self) -> Any:
        if self.peek() == "|":  # a leading bar, as prettier writes multi-line unions
            self.take()
        members = [self.postfix()]
        while self.peek() == "|":
            self.take()
            members.append(self.postfix())
        return members[0] if len(members) == 1 else Union(tuple(members))

    def postfix(self) -> Any:
        node = self.primary()
        while self.peek() == "[":
            self.take("[")
            self.take("]")
            node = ArrayOf(node)
        return node

    def primary(self) -> Any:
        token = self.peek()
        if token == "{":
            return ObjectType(self.members())
        if token == "(":
            self.take()
            inner = self.union()
            self.take(")")
            return inner
        self.take()
        if token.startswith('"'):
            return Literal(token.strip('"'))
        if token in ("true", "false"):
            return Literal(token == "true")
        args: list[Any] = []
        if self.peek() == "<":
            self.take()
            args.append(self.union())
            while self.peek() == ",":
                self.take()
                args.append(self.union())
            self.take(">")
        return Ref(token, tuple(args))


def load_types(path: Path = TYPES_FILE) -> dict[str, Any]:
    """Parse the declarations in ``types.ts`` into ``{name: type}``."""
    return _Parser(_tokenise(path.read_text(encoding="utf-8"))).declarations()


def _all_fields(declared: dict[str, Any], obj: ObjectType) -> dict[str, tuple[Any, bool]]:
    """An interface's own fields plus those inherited through ``extends``."""
    fields: dict[str, tuple[Any, bool]] = {}
    for parent in obj.extends:
        fields.update(_all_fields(declared, declared[parent]))
    fields.update(obj.fields)
    return fields


def _kind(value: Any) -> str:
    return "null" if value is None else type(value).__name__


def _check_ref(declared: dict[str, Any], ref: Ref, value: Any, path: str) -> list[str]:
    """Validate against a named type: a built-in, ``Record<string, T>`` or a declared interface or alias."""
    if ref.name == "number":
        ok = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
        return [] if ok else [f"{path}: expected a finite number, got {_kind(value)} {value!r}"]
    if ref.name == "string":
        return [] if isinstance(value, str) else [f"{path}: expected a string, got {_kind(value)}"]
    if ref.name == "boolean":
        return [] if isinstance(value, bool) else [f"{path}: expected a boolean, got {_kind(value)}"]
    if ref.name == "null":
        return [] if value is None else [f"{path}: expected null, got {_kind(value)}"]
    if ref.name == "Record":
        if not isinstance(value, dict):
            return [f"{path}: expected an object, got {_kind(value)}"]
        return [problem for key, item in value.items() for problem in validate(declared, ref.args[1], item, f"{path}.{key}")]
    if ref.name in declared:
        return validate(declared, declared[ref.name], value, path)
    raise ValueError(f"unknown type {ref.name!r} at {path}")


def _check_object(declared: dict[str, Any], obj: ObjectType, value: Any, path: str) -> list[str]:
    """Validate an object: required fields present, each field of the right type, and no undeclared fields."""
    if not isinstance(value, dict):
        return [f"{path}: expected an object, got {_kind(value)}"]
    fields = _all_fields(declared, obj)
    problems = [f"{path}.{name}: required field is missing" for name, (_, optional) in fields.items() if not optional and name not in value]
    problems += [f"{path}.{name}: field is not declared in types.ts" for name in value if name not in fields]
    for name, (field_type, _) in fields.items():
        if name in value:
            problems += validate(declared, field_type, value[name], f"{path}.{name}")
    return problems


def validate(declared: dict[str, Any], expected: Any, value: Any, path: str = "$") -> list[str]:
    """List the ways ``value`` fails to match the type ``expected`` (an empty list means it matches)."""
    if isinstance(expected, Literal):
        return [] if value == expected.value and type(value) is type(expected.value) else [f"{path}: expected {expected.value!r}, got {value!r}"]
    if isinstance(expected, ArrayOf):
        if not isinstance(value, list):
            return [f"{path}: expected an array, got {_kind(value)}"]
        return [problem for i, item in enumerate(value) for problem in validate(declared, expected.item, item, f"{path}[{i}]")]
    if isinstance(expected, Union):
        attempts = [validate(declared, member, value, path) for member in expected.members]
        if any(not attempt for attempt in attempts):
            return []
        return min(attempts, key=len)
    if isinstance(expected, ObjectType):
        return _check_object(declared, expected, value, path)
    return _check_ref(declared, expected, value, path)


def check_payload(type_name: str, payload: Any, declared: dict[str, Any] | None = None) -> list[str]:
    """Problems found when ``payload`` is read as the interface ``type_name``."""
    types = declared if declared is not None else load_types()
    return validate(types, Ref(type_name), payload, "$")
