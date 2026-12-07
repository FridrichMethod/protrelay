"""Read BoltzGen YAML with the pinned parser's explicit-key and merge semantics."""

import yaml


class _DesignLoader(yaml.SafeLoader):
    def __init__(self, stream):
        super().__init__(stream)
        self.checked = set()

    def flatten_mapping(self, node):
        # Flattening mutates the node; a merge alias may visit the same mapping again.
        if node not in self.checked:
            self.checked.add(node)
            keys = set()
            for field, _ in node.value:
                if field.tag == "tag:yaml.org,2002:merge":
                    key = (True, "<<")
                else:
                    if field.tag == "tag:yaml.org,2002:value":
                        field.tag = "tag:yaml.org,2002:str"
                    key = (False, self.construct_object(field))
                try:
                    if key in keys:
                        raise ValueError(f"duplicate key {key[1]!r} at {field.start_mark}")
                    keys.add(key)
                except TypeError:
                    raise ValueError(f"unhashable YAML key at {field.start_mark}") from None
        super().flatten_mapping(node)


def load_yaml(stream):
    """Parse a single safe YAML document, retaining the file and line in diagnostics."""
    try:
        return yaml.load(stream, Loader=_DesignLoader)
    except yaml.YAMLError as error:
        raise ValueError(str(error)) from error
