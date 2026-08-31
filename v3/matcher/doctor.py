"""Environment preflight: data, dependencies, GPU, API key, discovered model tiers."""

from rich.console import Console
from rich.table import Table

from .config import load_config

OK = "[green]OK[/green]"
WARN = "[yellow]WARN[/yellow]"
FAIL = "[red]FAIL[/red]"


def run_doctor(config_path=None, console=None):
    console = console or Console()
    cfg = load_config(config_path)
    console.print("[bold]Product Matcher v3 — doctor[/bold]\n")
    failures = 0

    # Data
    from .ingest.loader import discover_shops

    shops = discover_shops(cfg.input_root)
    status = OK if shops else FAIL
    failures += 0 if shops else 1
    console.print(f"{status} data root: {cfg.input_root} ({len(shops)} shops found)")

    # Mandatory deps — every one of these is required, no fallbacks.
    from .deps import dependency_report

    for module, purpose, ok, detail in dependency_report():
        if ok:
            console.print(f"{OK} {module} {detail} ({purpose})")
        else:
            failures += 1
            console.print(f"{FAIL} {module} MISSING ({purpose})")

    # GPU
    try:
        import torch

        if torch.cuda.is_available():
            console.print(f"{OK} CUDA: {torch.cuda.get_device_name(0)}")
        else:
            # CPU works, it is just far slower: the reranker is a cross-encoder
            # and does one forward pass per candidate pair.
            console.print(
                f"{WARN} CUDA not available — embeddings and reranker will run on CPU "
                f"({torch.get_num_threads()} threads), which is much slower"
            )
    except ImportError:
        failures += 1
        console.print(f"{FAIL} torch not installed")

    # API key + model discovery
    if not cfg.ai.api_key:
        console.print(f"{WARN} {cfg.ai.api_key_env} not set — AI adjudication will be skipped")
        _verdict(console, failures)
        return

    console.print(f"{OK} {cfg.ai.api_key_env} present")
    from .ai.client import make_client

    client = make_client(cfg.ai, timeout=30)
    try:
        zen_models = set(client.list_models(cfg.ai.base_url))
        go_models = set(client.list_models(cfg.ai.go_base_url))
        models = sorted(zen_models | go_models)
    finally:
        client.close()
    if models:
        console.print(f"{OK} model discovery: {len(zen_models)} Zen + {len(go_models)} Go models")
    else:
        console.print(f"{WARN} could not list models from Zen/Go endpoints (will use configured tiers)")
        models = []

    table = Table(title="Model tiers (routing order)", border_style="dim")
    table.add_column("Tier")
    table.add_column("Model")
    table.add_column("On key")
    table.add_column("Price in/out per 1M")
    from .ai.tiers import GO_ENDPOINT_TIERS, PAID_TIERS, TIER_ORDER

    for tier in TIER_ORDER:
        for name in cfg.ai.tiers.get(tier, []):
            price = cfg.ai.price_for(name)
            pool = go_models if tier in GO_ENDPOINT_TIERS else zen_models
            if not models:
                available = "?"
            elif name in pool:
                available = "yes"
            else:
                available = "[red]no[/red]"
            price_str = f"${price.input:.2f} / ${price.output:.2f}" if tier in PAID_TIERS else "free/quota"
            table.add_row(tier, name, available, price_str)
    console.print(table)
    if models:
        configured = {n for tier in cfg.ai.tiers.values() for n in tier}
        extra = [m for m in models if m not in configured]
        if extra:
            console.print(f"Other models on this key: {', '.join(sorted(extra)[:20])}")
    _verdict(console, failures)


def _verdict(console, failures):
    if failures:
        console.print(
            f"\n[red bold]{failures} check(s) FAILED — fix them before running the pipeline.[/red bold]"
        )
        raise SystemExit(1)
    console.print("\n[green bold]All mandatory checks passed.[/green bold]")
