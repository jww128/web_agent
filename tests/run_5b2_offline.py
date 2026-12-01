"""The reviewed 5B-2 selection, using the pre-collection isolation from 5B-1."""
from run_5b1_offline import main


ADDITIONAL_FILES = (
    "test_event_store.py", "test_checkpoint.py", "test_node_wrappers.py",
    "test_execution.py", "test_recovery_view.py", "test_state_projector.py",
    "test_message_rebuilder.py", "test_graph_event_bridge.py",
    "test_progress_snapshot.py", "test_snapshot_review.py", "test_environment_summary.py",
    "test_branch_summary.py", "test_candidate_context.py", "test_rollback_loop.py",
    "test_rollback_console.py", "test_rag_client.py", "test_rag_delivery.py", "test_main.py",
)
DESELECT = (
    "test_main.py::test_module_entry_parses_before_initialization",
    "test_main.py::test_new_resume_and_finished_paths_across_processes",
)


if __name__ == "__main__":
    raise SystemExit(main(stage="5B-2", additional_files=ADDITIONAL_FILES,
        contract_files=("test_foundation_contracts.py", "test_package_migration.py"), deselect=DESELECT))
