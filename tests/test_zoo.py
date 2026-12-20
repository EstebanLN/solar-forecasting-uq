"""solar_uq.zoo is the one place models are built from Optuna best_params."""
import torch

from solar_uq import zoo

BP = {
    "mlp": dict(n_layers=2, hidden_dim=32, dropout=0.1),
    "resnet": dict(base=8, emb_dim=16, hidden_t=16, dropout=0.1, n_lstm_layers=1),
    "graphsage": dict(hidden_g=16, n_sage_layers=1, hidden_t=16, n_lstm_layers=1,
                      dropout_head=0.1, input_bn=False, concat_agg=True, k_neighbors=4),
    "convgraph": dict(base_c=8, emb_c=16, base_n=8, emb_n=16, hidden_g=16, n_sage_layers=1,
                      concat_agg=True, hidden_t=16, n_lstm_layers=1, dropout=0.1),
}
BP["fusion_resnet"] = dict(BP["resnet"], tab_hidden=16)
BP["fusion_graphsage"] = dict(BP["graphsage"], tab_hidden=16)


def test_every_architecture_builds_reproducibly():
    for arch in zoo.ARCHS:
        torch.manual_seed(0)
        a = zoo.build_model(arch, BP[arch], patch=16, L=6, d_tab=9)
        torch.manual_seed(0)
        b = zoo.build_model(arch, BP[arch], patch=16, L=6, d_tab=9)
        sa, sb = a.state_dict(), b.state_dict()
        assert sa.keys() == sb.keys() and all(torch.equal(sa[k], sb[k]) for k in sa), arch


def test_graph_without_k_neighbors_is_the_fixed_8_neighbour_grid():
    bp = {k: v for k, v in BP["graphsage"].items() if k != "k_neighbors"}
    m = zoo.build_model("graphsage", bp, patch=16, L=6)
    knn = zoo.build_model("graphsage", dict(bp, k_neighbors=4), patch=16, L=6)
    assert m.edge_weight is None and knn.edge_weight is not None


def test_sat_only_registry_matches_the_zoo():
    assert set(zoo.SAT_ONLY_RUNS) <= set(zoo.ARCHS)
    for arch, cfg in zoo.SAT_ONLY_RUNS.items():
        assert {"v1", "v2", "sgld", "variance", "dataset"} <= set(cfg), arch
        assert cfg["v2"] == zoo.ARCHS[arch]["runs"], arch


def test_every_architecture_takes_a_variance_head():
    from solar_uq.variance_net import make_variance_model
    B, L = 2, 3
    x = {"sat": torch.randn(B, L, 16, 16, 16), "graph": torch.randn(B, L, 256, 16),
         "tab": torch.randn(B, L, 9), "neigh": torch.randn(B, L, 8, 16, 16, 16)}
    feed = {"mlp": ("sat",), "resnet": ("sat",), "graphsage": ("graph",), "convgraph": ("sat", "neigh"),
            "fusion_resnet": ("sat", "tab"), "fusion_graphsage": ("graph", "tab")}
    for arch in zoo.ARCHS:
        m = make_variance_model(zoo.build_model(arch, BP[arch], patch=16, L=L, d_tab=9)).eval()
        assert m(*(x[k] for k in feed[arch])).shape == (B, 2), arch
        batch = (*(x[k] for k in feed[arch]), torch.zeros(B))
        assert len(zoo.inputs(batch, zoo.ARCHS[arch]["two_input"], "cpu")) == len(feed[arch]), arch
