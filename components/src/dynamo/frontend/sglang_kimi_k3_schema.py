import copy
from typing import Any

from dynamo.llm.exceptions import InvalidArgument


class ToolSchema:
    """A tool-parameter JSON Schema, canonicalised as the Kimi platform ("walle") does.

    Each rule is a KVV tool_call_json_schema case (MC-17/18/19/23):

    * A typeless schema takes its type from what it constrains: enum values that are all strings,
      all numbers, all booleans or all null give that type, and a mixed or non-scalar enum is
      dropped; a pattern gives string.
    * A type with several members (["array", "null"]) is kept as written. walle drops it to {},
      any value, but generating against {} let the model answer null or {} where KVV's
      TestEnforcerCases 22/41 validate against the original schema. Its enum keeps the values
      matching any member; required stays when "object" is a member.
    * Enum values that do not match the type are dropped, and the enum with them when none is left.
    * Required names not in properties are dropped; required without properties, or on a schema
      that is not an object (a typeless one included), is dropped.
    * Impossible bounds (minLength > maxLength and the like) make the schema {}.
    * format and uniqueItems are dropped.
    * $ref with sibling keywords keeps only the $ref and annotations.
    * anyOf: the parent's type and constraints move into each branch; a branch whose type
      conflicts with the parent's is dropped; with every branch dropped the schema is {}.

    Attributes:
        root: the schema as sent
    """

    SET_ANNOTATIONS = frozenset({"description", "title", "default", "examples", "$comment"})
    SET_DROPPED = frozenset({"format", "uniqueItems"})
    LIST_LOOKAROUNDS = ("(?<=", "(?<!", "(?=", "(?!")
    SET_SCHEMA_MAPS = frozenset(
        {"properties", "patternProperties", "$defs", "definitions", "dependentSchemas"}
    )
    SET_NON_SCHEMA_KEYS = frozenset(
        {"pattern", "enum", "const", "default", "examples", "required", "description", "title"}
    )
    LIST_BOUNDS = (
        ("minLength", "maxLength"),
        ("minimum", "maximum"),
        ("minItems", "maxItems"),
        ("minProperties", "maxProperties"),
    )
    SET_LOWER_BOUNDS = frozenset(low for low, _ in LIST_BOUNDS)
    SET_UPPER_BOUNDS = frozenset(high for _, high in LIST_BOUNDS)
    LIST_UNREACHABLE_KEYS = ("maxLength", "maxItems", "maxProperties")
    TOKEN_BYTES_MAX = 256
    UNCAPPED_TOKENS = 65536
    DEFS_PREFIX = "#/$defs/"

    def __init__(self, root: Any) -> None:  # noqa: ANN401 -- any parsed JSON
        self.root = root
        self._canonical_root: Any = None

    def canonical(self) -> Any:  # noqa: ANN401 -- any parsed JSON
        """The canonical schema; the schema as sent is left unchanged.

        Returns:
            the canonical schema, or the value itself when it is not an object
        """
        if not isinstance(self.root, dict):
            return self.root
        self._canonical_root = copy.deepcopy(self.root)
        return self._node(self._canonical_root)

    def is_finite(self) -> bool:
        """Whether every reachable subschema admits a finite instance.

        Reachable means through properties, items, additionalProperties or $ref, optional or not.
        An anyOf has an instance if any branch has; a typeless schema with properties or required
        counts as an object, and one with items as an array.

        Returns:
            False when some subschema always recurses into itself
        """
        set_seen: set[int] = set()
        list_pending = [self.root]
        while list_pending:
            schema = list_pending.pop()
            if not isinstance(schema, dict) or id(schema) in set_seen:
                continue
            set_seen.add(id(schema))
            if not self._has_instance(schema, frozenset()):
                return False
            map_defs = self._map_defs()
            if schema.get("$ref") in map_defs:
                list_pending.append(map_defs[schema["$ref"]])
            if isinstance(schema.get("properties"), dict):
                list_pending.extend(schema["properties"].values())
            for key in ("items", "additionalProperties"):
                if isinstance(schema.get(key), dict):
                    list_pending.append(schema[key])
        return True

    @classmethod
    def canonicalize_tools(cls, list_tools: Any, where: str = "tools") -> bool:  # noqa: ANN401
        """Canonicalise every function tool's parameters in place.

        Args:
            list_tools: the request's tools
            where: the field name, for the error message

        Returns:
            True when a schema changed

        Raises:
            InvalidArgument: a tool's parameters admit no finite value
        """
        if not isinstance(list_tools, list):
            return False
        is_changed = False
        for tool_index, tool in enumerate(list_tools):
            function = tool.get("function") if isinstance(tool, dict) else None
            if not isinstance(function, dict) or not isinstance(function.get("parameters"), dict):
                continue
            schema = cls(function["parameters"])
            canonical = schema.canonical()
            if not schema.is_finite():
                raise InvalidArgument(
                    f"'{where}[{tool_index}].function.parameters': invalid schema: no finite value "
                    "satisfies it (a required property or a non-empty array always recurses into "
                    "itself)."
                )
            if canonical != function["parameters"]:
                function["parameters"] = canonical
                is_changed = True
        return is_changed

    @classmethod
    def canonicalize_response_format(cls, response_format: Any) -> bool:  # noqa: ANN401
        """Canonicalise response_format.json_schema.schema in place (MC-17, uniqueItems).

        Args:
            response_format: the request's response_format

        Returns:
            True when the schema changed
        """
        if not isinstance(response_format, dict) or response_format.get("type") != "json_schema":
            return False
        json_schema = response_format.get("json_schema")
        if not isinstance(json_schema, dict) or not isinstance(json_schema.get("schema"), dict):
            return False
        canonical = cls(json_schema["schema"]).canonical()
        if canonical == json_schema["schema"]:
            return False
        json_schema["schema"] = canonical
        return True

    @classmethod
    def grammar_schema(cls, schema: Any) -> Any:  # noqa: ANN401 -- any parsed JSON
        """A copy of a schema whose patterns mean what JSON Schema says, for the grammar only.

        JSON Schema's pattern matches anywhere in the string, the grammar's matches the whole
        string: an unanchored side gets ".*". A lookaround, which the grammar cannot compile,
        drops the pattern. The schema the prompt shows is not changed.

        Args:
            schema: a tool's parameters

        Returns:
            the schema for the grammar
        """
        schema = copy.deepcopy(schema)
        cls._search_patterns(schema)
        return schema

    @classmethod
    def _search_patterns(cls, schema: Any) -> None:  # noqa: ANN401 -- any parsed JSON
        """Rewrite every pattern in a schema node and its subschemas in place."""
        if isinstance(schema, list):
            for child in schema:
                cls._search_patterns(child)
            return
        if not isinstance(schema, dict):
            return
        pattern = schema.get("pattern")
        if isinstance(pattern, str):
            if any(look in pattern for look in cls.LIST_LOOKAROUNDS):
                del schema["pattern"]
            else:
                schema["pattern"] = cls._search_pattern(pattern)
        for key, child in schema.items():
            if key in cls.SET_SCHEMA_MAPS and isinstance(child, dict):
                for subschema in child.values():
                    cls._search_patterns(subschema)
            elif key not in cls.SET_NON_SCHEMA_KEYS:
                cls._search_patterns(child)

    @staticmethod
    def _search_pattern(pattern: str) -> str:
        """A full-match regex matching what the search regex pattern matches somewhere."""
        is_start_anchored = pattern.startswith("^")
        is_end_anchored = pattern.endswith("$") and not pattern.endswith("\\$")
        if is_start_anchored and is_end_anchored:
            return pattern
        body = pattern[1 if is_start_anchored else 0 : -1 if is_end_anchored else None]
        return f"{'' if is_start_anchored else '.*'}(?:{body}){'' if is_end_anchored else '.*'}"

    @classmethod
    def drop_unreachable_bounds(cls, schema: Any, max_tokens: Any) -> bool:  # noqa: ANN401
        """Drop length bounds no output of the request can reach, in place.

        A huge maxLength (5,000,000) let constrained decoding spell the XTML markers as plain
        text and loop on them to max_tokens (12-12 issue 3). A bound above TOKEN_BYTES_MAX times
        the token cap constrains nothing, so dropping it keeps the schema's meaning.

        Args:
            schema: the tool schema
            max_tokens: the request's output token cap; anything but a positive int means none

        Returns:
            True when a bound was dropped
        """
        has_cap = isinstance(max_tokens, int) and max_tokens > 0
        limit = cls.TOKEN_BYTES_MAX * (max_tokens if has_cap else cls.UNCAPPED_TOKENS)
        is_changed = False
        set_seen: set[int] = set()
        list_pending = [schema]
        while list_pending:
            value = list_pending.pop()
            if isinstance(value, list):
                list_pending.extend(value)
                continue
            if not isinstance(value, dict) or id(value) in set_seen:
                continue
            set_seen.add(id(value))
            for key in cls.LIST_UNREACHABLE_KEYS:
                bound = value.get(key)
                if isinstance(bound, int | float) and not isinstance(bound, bool) and bound > limit:
                    value.pop(key)
                    is_changed = True
            list_pending.extend(value.values())
        return is_changed

    @staticmethod
    def enum_type(list_values: list[Any]) -> str | None:
        """The one scalar type all enum values share.

        Args:
            list_values: the enum

        Returns:
            the type, or None when the values are mixed or not scalar
        """
        set_kinds = set()
        for value in list_values:
            if value is None:
                set_kinds.add("null")
            elif isinstance(value, bool):
                set_kinds.add("boolean")
            elif isinstance(value, int | float):
                set_kinds.add("number")
            elif isinstance(value, str):
                set_kinds.add("string")
            else:
                return None
        return set_kinds.pop() if len(set_kinds) == 1 else None

    @classmethod
    def matches(cls, value: Any, schema_type: Any) -> bool:  # noqa: ANN401 -- any parsed JSON
        """Whether a value has a JSON Schema type, or any member of a type list.

        Args:
            value: the value
            schema_type: a type name or a list of them

        Returns:
            True when it matches; an unknown type matches anything
        """
        if isinstance(schema_type, list):
            return any(cls.matches(value, member) for member in schema_type)
        is_number = isinstance(value, int | float) and not isinstance(value, bool)
        map_checks = {
            "null": value is None,
            "boolean": isinstance(value, bool),
            "integer": isinstance(value, int) and not isinstance(value, bool),
            "number": is_number,
            "string": isinstance(value, str),
            "object": isinstance(value, dict),
            "array": isinstance(value, list),
        }
        return map_checks.get(schema_type, True)

    @staticmethod
    def _single_type(schema: dict[str, Any]) -> Any:  # noqa: ANN401 -- any parsed JSON
        """The schema's one type: a one-member list unwrapped, several members giving None."""
        schema_type = schema.get("type")
        if isinstance(schema_type, list):
            return schema_type[0] if len(schema_type) == 1 else None
        return schema_type

    @staticmethod
    def _compatible(parent_type: Any, child_type: Any) -> bool:  # noqa: ANN401
        """Whether an anyOf branch's type can stand under its parent's."""
        return (
            parent_type is None
            or child_type is None
            or parent_type == child_type
            or {parent_type, child_type} == {"number", "integer"}
        )

    def _resolve(self, ref: Any) -> Any:  # noqa: ANN401 -- any parsed JSON
        """The node a local #/ reference points at in the schema being canonicalised, or None."""
        if not isinstance(ref, str) or not ref.startswith("#/"):
            return None
        node = self._canonical_root
        for part in ref[2:].split("/"):
            if not isinstance(node, dict) or part not in node:
                return None
            node = node[part]
        return node

    def _node(self, schema: Any) -> Any:  # noqa: ANN401 -- any parsed JSON
        """Canonicalise one subschema."""
        if not isinstance(schema, dict):
            return schema
        schema = {key: value for key, value in schema.items() if key not in self.SET_DROPPED}
        if "$ref" in schema:
            if "anyOf" in schema:
                return self._node(
                    {
                        key: value
                        for key, value in schema.items()
                        if key in self.SET_ANNOTATIONS or key in ("anyOf", "$defs")
                    }
                )
            return self._children(
                {
                    key: value
                    for key, value in schema.items()
                    if key in self.SET_ANNOTATIONS or key in ("$ref", "$defs")
                }
            )
        schema_type = schema.get("type")
        if isinstance(schema_type, list) and len(schema_type) <= 1:
            schema_type = schema_type[0] if schema_type else None
        if "anyOf" in schema:
            return self._any_of(schema)
        if schema_type is None and "enum" in schema:
            enum_type = self.enum_type(schema["enum"]) if isinstance(schema["enum"], list) else None
            if enum_type is None:
                schema.pop("enum")
            else:
                schema["type"] = schema_type = enum_type
        elif schema_type is None and "pattern" in schema:
            schema["type"] = schema_type = "string"
        if isinstance(schema.get("enum"), list) and schema_type is not None:
            list_kept = [value for value in schema["enum"] if self.matches(value, schema_type)]
            if list_kept:
                schema["enum"] = list_kept
            else:
                schema.pop("enum")
        for low, high in self.LIST_BOUNDS:
            if (
                isinstance(schema.get(low), int | float)
                and isinstance(schema.get(high), int | float)
                and schema[low] > schema[high]
            ):
                return {}
        if "required" in schema:
            self._keep_declared_required(schema=schema, schema_type=schema_type)
        return self._children(schema)

    @staticmethod
    def _keep_declared_required(schema: dict[str, Any], schema_type: Any) -> None:  # noqa: ANN401
        """Keep only required names an object schema declares; drop required otherwise."""
        properties = (
            schema.get("properties") if isinstance(schema.get("properties"), dict) else None
        )
        is_object = schema_type == "object" or (
            isinstance(schema_type, list) and "object" in schema_type
        )
        list_required = []
        if is_object and isinstance(schema["required"], list) and properties is not None:
            list_required = [
                name
                for name in schema["required"]
                if isinstance(name, str) and name and name in properties
            ]
        if list_required:
            schema["required"] = list_required
        else:
            schema.pop("required")

    def _children(self, schema: dict[str, Any]) -> dict[str, Any]:
        """Canonicalise a schema's subschemas in place."""
        for key in ("properties", "$defs"):
            if isinstance(schema.get(key), dict):
                schema[key] = {name: self._node(child) for name, child in schema[key].items()}
        for key in ("items", "additionalProperties", "not"):
            if isinstance(schema.get(key), dict):
                schema[key] = self._node(schema[key])
        for key in ("allOf", "oneOf"):
            if isinstance(schema.get(key), list):
                schema[key] = [self._node(child) for child in schema[key]]
        return schema

    def _any_of(self, schema: dict[str, Any]) -> dict[str, Any]:
        """Move the parent's type and constraints into each anyOf branch."""
        list_branches = schema.pop("anyOf")
        parent_type = schema.pop("type", None)
        union = None
        if isinstance(parent_type, list):
            if len(parent_type) > 1:
                union = parent_type
            parent_type = parent_type[0] if len(parent_type) == 1 else None
        map_constraints = {
            key: value
            for key, value in schema.items()
            if key not in self.SET_ANNOTATIONS and key != "$defs"
        }
        for key in map_constraints:
            schema.pop(key)
        list_merged = []
        for branch in list_branches if isinstance(list_branches, list) else []:
            if not isinstance(branch, dict):
                continue
            target = self._resolve(branch["$ref"]) if "$ref" in branch else branch
            branch_type = self._single_type(target) if isinstance(target, dict) else None
            if not self._compatible(parent_type, branch_type):
                continue
            if "$ref" in branch:
                list_merged.append(self._node(branch))
                continue
            list_merged.append(
                self._node(
                    self._merge_branch(
                        branch=branch,
                        map_constraints=map_constraints,
                        parent_type=parent_type,
                    )
                )
            )
        if not list_merged:
            return {}
        schema["anyOf"] = list_merged
        if union is not None:
            schema["type"] = union
        return self._children(schema)

    def _merge_branch(
        self,
        branch: dict[str, Any],
        map_constraints: dict[str, Any],
        parent_type: Any,  # noqa: ANN401 -- any parsed JSON
    ) -> dict[str, Any]:
        """One anyOf branch with the parent's constraints, the tighter bound winning."""
        merged = dict(branch)
        for key, value in map_constraints.items():
            if key in self.SET_LOWER_BOUNDS and isinstance(merged.get(key), int | float):
                merged[key] = max(merged[key], value)
            elif key in self.SET_UPPER_BOUNDS and isinstance(merged.get(key), int | float):
                merged[key] = min(merged[key], value)
            else:
                merged.setdefault(key, value)
        if parent_type is not None and "type" not in merged:
            merged["type"] = parent_type
        if "type" not in merged and ("required" in merged or "properties" in merged):
            merged["type"] = "object"
        return merged

    def _map_defs(self) -> dict[str, Any]:
        """The root's $defs by their reference."""
        root = self.root if isinstance(self.root, dict) else {}
        if not isinstance(root.get("$defs"), dict):
            return {}
        return {self.DEFS_PREFIX + name: value for name, value in root["$defs"].items()}

    def _has_instance(self, schema: Any, set_visiting: frozenset[str]) -> bool:  # noqa: ANN401
        """Whether one subschema admits a finite instance, as sent."""
        if not isinstance(schema, dict):
            return True
        map_defs = self._map_defs()
        if "$ref" in schema and schema["$ref"] in map_defs:
            if schema["$ref"] in set_visiting:
                return False
            return self._has_instance(map_defs[schema["$ref"]], set_visiting | {schema["$ref"]})
        if isinstance(schema.get("anyOf"), list):
            return any(self._has_instance(branch, set_visiting) for branch in schema["anyOf"])
        schema_type = schema.get("type")
        if isinstance(schema_type, list) and len(schema_type) > 1:
            return any(
                self._has_instance({**schema, "type": member}, set_visiting)
                for member in schema_type
            )
        if isinstance(schema_type, list) and len(schema_type) == 1:
            schema_type = schema_type[0]
        if schema_type == "object" or (
            schema_type is None and ("properties" in schema or "required" in schema)
        ):
            properties = (
                schema.get("properties") if isinstance(schema.get("properties"), dict) else {}
            )
            return all(
                self._has_instance(properties.get(name, {}), set_visiting)
                for name in schema.get("required") or []
                if isinstance(name, str)
            )
        if schema_type == "array" or (schema_type is None and "items" in schema):
            return (schema.get("minItems") or 0) == 0 or self._has_instance(
                schema.get("items", {}),
                set_visiting,
            )
        return True
