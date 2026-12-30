from pathlib import Path

from fedsoar.config import load_config

ROOT = Path(__file__).resolve().parents[1]


def test_base_config_and_override() -> None:
    config = load_config(
        ROOT / "configs" / "cifar100-random.yaml",
        ["experiment.seed=3", "fedsoar.graph_neighbors=10"],
    )
    assert config.data.partition == "dirichlet"
    assert config.fedsoar.hybrid_mode == "regls"
    assert config.data.alpha == 0.3
    assert config.experiment.seed == 3
    assert config.fedsoar.graph_neighbors == 10


def test_ablation_configs_select_explicit_modes() -> None:
    fixed = load_config(ROOT / "configs" / "ablation-fixed-hybrid.yaml")
    no_vgae = load_config(ROOT / "configs" / "ablation-no-vgae.yaml")
    hard = load_config(ROOT / "configs" / "ablation-hard-gmm.yaml")
    legacy = load_config(ROOT / "configs" / "ablation-legacy-adaptive.yaml")
    assert legacy.fedsoar.hybrid_mode == "adaptive"
    assert fixed.fedsoar.hybrid_mode == "fixed"
    assert no_vgae.fedsoar.embedding_mode == "summaries"
    assert hard.fedsoar.hard_memberships


def test_child_config_overrides_base(tmp_path: Path) -> None:
    base = (ROOT / "configs" / "smoke.yaml").read_text(encoding="utf-8")
    (tmp_path / "base.yaml").write_text(base, encoding="utf-8")
    child = tmp_path / "child.yaml"
    child.write_text("_base_: base.yaml\nfedsoar:\n  vgae_epochs: 7\n", encoding="utf-8")
    assert load_config(child).fedsoar.vgae_epochs == 7
    assert load_config(child, ["fedsoar.vgae_epochs=8"]).fedsoar.vgae_epochs == 8
