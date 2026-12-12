from tools.registry import ToolRegistry, create_default_registry


def test_create_default_registry_registers_builtin_tools():
    registry = create_default_registry()

    assert isinstance(registry, ToolRegistry)
    assert registry.get("read_file") is not None
