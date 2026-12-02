"""Valid checkpoint entry names, checked before production initialization."""



_ENTRY_NODES = frozenset(
    {"recon", "recon_tool", "analyze", "exploit", "exploit_tool", "verify", "snapshot", "retry", "rollback_prepare"}
    | {"context_recon", "context_analyze", "context_exploit", "analyze_tool", "rag_prepare", "rag_select", "rag_material"}
)
