"""5B-3 capability contracts plus the reviewed 5B-2 regression selection."""
from run_5b1_offline import main
from run_5b2_offline import ADDITIONAL_FILES, DESELECT


if __name__ == "__main__":
    raise SystemExit(main(stage="5B-3", additional_files=ADDITIONAL_FILES,
        contract_files=("test_foundation_contracts.py", "test_package_migration.py",
                        "test_tool_registry.py", "test_browser_adapter.py"), deselect=DESELECT))
